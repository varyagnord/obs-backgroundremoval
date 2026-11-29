"""Verify the fused head on the hardware and measure the complete XRT call."""
import argparse
import csv
import json
from pathlib import Path
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns, perf_counter_ns

import ml_dtypes
import numpy as np
import pyxrt
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport

from design import CHANNELS, HEIGHT, IH, INPUT_TILE, IW, OH, OUTPUT_TILE, OW, TILES, WIDTH, IMAGE_INPUT
from tail import LO_FRAME, LO_SIZE, RGB_FRAME, RGB_SIZE
from projection import ATTENTION_FRAME, ATTENTION_SIZE, FEATURE_FRAME, FEATURE_SIZE
from depthwise import (HIGH_FRAME, HIGH_SIZE, LOW_FRAME as MLFF_LOW_FRAME,
                       LOW_SIZE as MLFF_LOW_SIZE, POOL_FRAME, POOL_SIZE, RAW_FRAME, RAW_SIZE,
                       STEM_MARGIN, STEM_RGB_FRAME, STEM_RGB_SIZE)


def pack(frame, dest, gather):
    shape = (HEIGHT + 4, WIDTH + 6, CHANNELS)
    padded = dest.reshape(shape) if gather else np.zeros(shape, dtype=np.uint16)
    inner = padded[2:HEIGHT + 2, 2:WIDTH + 2]
    inner[:, :, :19] = frame.transpose(1, 2, 0).astype(ml_dtypes.bfloat16).view(np.uint16)
    inner[:, :, 19] = 0x3f80
    if gather:
        return
    windows = np.lib.stride_tricks.sliding_window_view(padded, (IH, IW), axis=(0, 1))
    np.copyto(dest.reshape(HEIGHT // OH, WIDTH // OW, IH, IW, CHANNELS),
              windows[::OH, ::OW].transpose(0, 1, 3, 4, 2))


def pack_tail(low, frame, dest):
    feature = dest[:LO_SIZE].reshape(LO_FRAME)
    inner = feature[2:2 + HEIGHT // 2, 2:2 + WIDTH // 2]
    inner[...] = low.transpose(1, 2, 0).astype(ml_dtypes.bfloat16).view(np.uint16)
    feature[:2, 2:2 + WIDTH // 2] = inner[:1]
    feature[2 + HEIGHT // 2:, 2:2 + WIDTH // 2] = inner[-1:]
    feature[:, :2] = feature[:, 2:3]
    feature[:, 2 + WIDTH // 2:] = feature[:, 1 + WIDTH // 2:2 + WIDTH // 2]
    pack_rgb(frame, dest[LO_SIZE:])


def pack_rgb(frame, storage):
    color = storage.reshape(RGB_FRAME)[2:2 + HEIGHT, 2:2 + WIDTH]
    color[:, :, :3] = frame.transpose(1, 2, 0).astype(ml_dtypes.bfloat16).view(np.uint16)
    color[:, :, 3] = 0x3f80


def pack_projection(frame, color, storage, attention):
    dims, size, halo = (ATTENTION_FRAME, ATTENTION_SIZE, 5) if attention else (FEATURE_FRAME, FEATURE_SIZE, 3)
    layer = storage[:size].reshape(dims)
    pixels = layer[halo:halo + HEIGHT // 2, halo:halo + WIDTH // 2]
    view = pixels.view(ml_dtypes.bfloat16)
    np.copyto(view[:, :, :67], frame[:67].transpose(1, 2, 0), casting="unsafe")
    pixels[:, :, 67] = 0x3f80
    if frame.shape[0] == 70 and not attention:
        np.copyto(view[:, :, 68:71], frame[67:].transpose(1, 2, 0), casting="unsafe")
    pack_rgb(color, storage[size:])


def pack_depthwise(frame, color, storage):
    layer = storage[:RAW_SIZE].reshape(RAW_FRAME)
    pixels = layer[6:6 + HEIGHT // 2, 6:6 + WIDTH // 2]
    np.copyto(pixels[..., :67].view(ml_dtypes.bfloat16), frame.transpose(1, 2, 0), casting="unsafe")
    pixels[..., 67] = 0x3f80
    pack_rgb(color, storage[RAW_SIZE:])


def pack_pointwise(frame, coarse, color, storage, avgpool):
    high_size, high_shape = (POOL_SIZE, POOL_FRAME) if avgpool else (HIGH_SIZE, HIGH_FRAME)
    high = storage[:high_size].reshape(high_shape)[6:6 + HEIGHT // 2, 6:6 + WIDTH // 2]
    if avgpool:
        np.copyto(high[..., :32].view(ml_dtypes.bfloat16),
                  frame[:32].transpose(1, 2, 0), casting="unsafe")
        rgb = color.transpose(1, 2, 0)
        for index in range(4):
            start = 32 + index * 3
            np.copyto(high[..., start:start + 3].view(ml_dtypes.bfloat16),
                      rgb[index // 2::2, index % 2::2], casting="unsafe")
        high[..., 44] = 0x3f80
    else:
        np.copyto(high[..., :35].view(ml_dtypes.bfloat16), frame.transpose(1, 2, 0), casting="unsafe")
        high[..., 35] = 0x3f80
    rgb_offset = high_size + MLFF_LOW_SIZE
    low = storage[high_size:rgb_offset].reshape(MLFF_LOW_FRAME)[4:4 + HEIGHT // 4, 4:4 + WIDTH // 4]
    np.copyto(low[..., :32].view(ml_dtypes.bfloat16), coarse.transpose(1, 2, 0), casting="unsafe")
    low[..., 32] = 0x3f80
    pack_rgb(color, storage[rgb_offset:])


def pack_stem(coarse, color, storage):
    low = storage[:MLFF_LOW_SIZE].reshape(MLFF_LOW_FRAME)[4:4 + HEIGHT // 4, 4:4 + WIDTH // 4]
    np.copyto(low[..., :32].view(ml_dtypes.bfloat16), coarse.transpose(1, 2, 0), casting="unsafe")
    low[..., 32] = 0x3f80
    pixel = storage[MLFF_LOW_SIZE:].reshape(STEM_RGB_FRAME)
    pixel = pixel[STEM_MARGIN:STEM_MARGIN + HEIGHT, STEM_MARGIN:STEM_MARGIN + WIDTH]
    np.copyto(pixel[..., :3].view(ml_dtypes.bfloat16), color.transpose(1, 2, 0), casting="unsafe")
    pixel[..., 3] = 0x3f80


def unpack(source, gather):
    if gather:
        return source.view(ml_dtypes.bfloat16).reshape(HEIGHT, WIDTH).astype(np.float32)
    tiled = source.view(ml_dtypes.bfloat16).reshape(HEIGHT // OH, WIDTH // OW, OH, OW)
    return tiled.transpose(0, 2, 1, 3).reshape(HEIGHT, WIDTH).astype(np.float32)


def stats(values):
    return {name: float(np.percentile(values, q)) for name, q in (("p50_ms", 50), ("p95_ms", 95),
                                                                  ("max_ms", 100))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--passes", type=int, default=100)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--timeline", type=Path)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--features", type=Path)
    ap.add_argument("--coarse", type=Path)
    ap.add_argument("--rgb", type=Path, default=Path("../quality.f32"))
    args = ap.parse_args()
    files = json.loads(args.image.read_text())
    gather, tail = files.get("gather", False), files.get("tail", False)
    projection = files.get("projection", False)
    attention = files.get("attention", False)
    depthwise = files.get("depthwise", False)
    pointwise = files.get("pointwise", False)
    avgpool = files.get("avgpool", False)
    stem = files.get("stem", False)
    device = pyxrt.device(0)
    image = pyxrt.xclbin(files["image"])
    device.register_xclbin(image)
    hardware = pyxrt.hw_context(device, image.get_uuid())
    entry, = image.get_kernels()
    kernel = pyxrt.kernel(hardware, entry.get_name())
    instructions = Path(files["inst"]).read_bytes()
    command = XrtTransport(device, len(instructions), pyxrt.bo.cacheable, kernel.group_id(1))
    if stem:
        input_values = MLFF_LOW_SIZE + STEM_RGB_SIZE
    elif pointwise:
        input_values = (POOL_SIZE if avgpool else HIGH_SIZE) + MLFF_LOW_SIZE + RGB_SIZE
    elif depthwise:
        input_values = RAW_SIZE + RGB_SIZE
    elif projection:
        input_values = (ATTENTION_SIZE if attention else FEATURE_SIZE) + RGB_SIZE
    elif tail:
        input_values = LO_SIZE + RGB_SIZE
    else:
        input_values = IMAGE_INPUT if gather else TILES * INPUT_TILE
    feed = XrtTransport(device, input_values * 2, pyxrt.bo.host_only, kernel.group_id(3))
    drain = XrtTransport(device, TILES * OUTPUT_TILE * 2, pyxrt.bo.host_only, kernel.group_id(4))
    command.host_bytes[:] = np.frombuffer(instructions, np.uint8)
    command.to_device(0, command.nbytes)
    runner = pyxrt.run(kernel)
    for index, arg in enumerate((3, command.handle(0, command.nbytes), command.nbytes,
                                 feed.handle(0, feed.nbytes), drain.handle(0, drain.nbytes))):
        runner.set_arg(index, arg)
    input_view = feed.host_bytes.view(np.uint16)
    matte_view = drain.host_bytes.view(np.uint16)
    input_view.fill(0)

    timestamps = []

    def invoke():
        start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        feed.to_device(0, feed.nbytes)
        runner.start()
        result = runner.wait(2000)
        if result != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"XRT head execution failed with status {result}")
        drain.from_device(0, drain.nbytes)
        end = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        timestamps.append((start, end))
        return (end - start) / 1e6

    if stem:
        frames = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 3, HEIGHT, WIDTH)
        coarse = np.memmap(args.coarse or "mlff2x-low-input.f32", mode="r", dtype=np.float32)
        coarse = coarse.reshape(-1, 32, HEIGHT // 4, WIDTH // 4)
        if len(coarse) != len(frames):
            raise ValueError("RGB and coarse features must have the same frame count")
    elif tail:
        if pointwise:
            path, channels = "mlff2x-high-input.f32", 35
            coarse = np.memmap(args.coarse or "mlff2x-low-input.f32", mode="r", dtype=np.float32)
            coarse = coarse.reshape(-1, 32, HEIGHT // 4, WIDTH // 4)
        elif depthwise:
            path, channels = "depthwise-input.f32", 67
        elif files.get("gates", False) or attention:
            path, channels = "gate-input.f32", 70
        elif projection:
            path, channels = "projection-input.f32", 67
        else:
            path, channels = "low.f32", 16
        frames = np.memmap(args.features or path, mode="r", dtype=np.float32).reshape(-1, channels, HEIGHT // 2, WIDTH // 2)
        colors = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 3, HEIGHT, WIDTH)
        if pointwise and len(coarse) != len(frames):
            raise ValueError("The two feature scales must have the same frame count")
        if len(colors) != len(frames):
            raise ValueError("Feature and RGB sequences must have the same frame count")
    else:
        frames = np.memmap(args.features or "features.f32", mode="r", dtype=np.float32).reshape(-1, 19, HEIGHT, WIDTH)
    if args.frames is not None:
        if args.frames < 1 or args.frames > len(frames):
            raise ValueError("Frame limit outside fixture bounds")
        frames = frames[:args.frames]
    print(json.dumps({"input_bytes_per_frame": feed.nbytes, "output_bytes_per_frame": drain.nbytes}),
          flush=True)
    prep, elapsed, end_to_end = [], [], []
    with args.output.open("wb") as masks:
        for index, frame in enumerate(frames):
            before = perf_counter_ns()
            if stem:
                pack_stem(coarse[index], frame, input_view)
            elif pointwise:
                pack_pointwise(frame, coarse[index], colors[index], input_view, avgpool)
            elif depthwise:
                pack_depthwise(frame, colors[index], input_view)
            elif projection:
                pack_projection(frame, colors[index], input_view, attention)
            elif tail:
                pack_tail(frame, colors[index], input_view)
            else:
                pack(frame, input_view, gather)
            prep.append((perf_counter_ns() - before) / 1e6)
            elapsed.append(invoke())
            alpha = unpack(matte_view, gather)
            end_to_end.append((perf_counter_ns() - before) / 1e6)
            if not np.isfinite(alpha).all():
                raise ValueError("Non-finite alpha")
            alpha.tofile(masks)
    for _ in range(5):
        invoke()
    timestamps.clear()
    repeats = [invoke() for _ in range(args.passes)]
    if args.timeline is not None:
        with args.timeline.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("frame", "start_mono_raw_ns", "end_mono_raw_ns"))
            writer.writerows((i, a, b) for i, (a, b) in enumerate(timestamps))
    print(json.dumps({"unique_frames": len(frames), "pack": stats(prep), "verify_xrt": stats(elapsed),
                      "distinct_frames_including_conversion": stats(end_to_end),
                      "warm_repeated_dispatch": stats(repeats)}))


if __name__ == "__main__":
    main()
