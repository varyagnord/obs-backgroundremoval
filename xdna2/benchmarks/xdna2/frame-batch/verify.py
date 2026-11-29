"""Validate XRT frame batches against reference alpha planes."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter_ns

from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
import ml_dtypes
import numpy as np
import pyxrt


def argument_sizes(mlir, entry):
    signature, = [line for line in mlir.read_text().splitlines()
                  if f"aie.runtime_sequence @{entry}(" in line]
    return [int(size) for size in re.findall(r"memref<(\d+)xui16>", signature)]


def read_layout(path):
    text = path.read_text()
    values = {name: int(value) for name, value in re.findall(r"pub const (\w+): usize = (\d+);", text)}
    table, = re.findall(r"(?ms)pub const MARKERS: .*? = \[\n(.*?)\n\];", text)
    markers = [tuple(map(int, re.findall(r"\d+", row))) for row in table.splitlines()]
    return values, markers


def buffers_for_frame(device, sizes, layout, markers, weights, frame):
    buffers = [XrtTransport(device, size * 2, pyxrt.bo.host_only, 0) for size in sizes]
    for buffer in buffers:
        buffer.host_bytes.fill(0)
    if weights is not None:
        work = buffers[0]
        work.host_bytes[work.nbytes - weights.size:] = weights
    for index, offset, rows, columns, row_stride, pixel_stride in markers:
        words = buffers[index].host_bytes.view(np.uint16)
        words[offset + np.arange(rows)[:, None] * row_stride + np.arange(columns) * pixel_stride] = 0x3F80

    write_frame(buffers, layout, frame)
    for buffer in buffers:
        buffer.to_device(0, buffer.nbytes)
    return buffers


def write_frame(buffers, layout, frame):
    height, width = layout["HEIGHT"], layout["WIDTH"]
    row_stride, pixel_stride = layout["RGB_ROW_STRIDE"], layout["RGB_PIXEL_STRIDE"]
    top, left = layout["RGB_PADDING"] * row_stride, layout["RGB_PADDING"] * pixel_stride
    words = buffers[layout["SHARED"]].host_bytes.view(ml_dtypes.bfloat16)
    start = layout["RGB_OFFSET"] + top
    rows = words[start:start + height * row_stride].reshape(height, row_stride)
    pixels = rows[:, left:left + width * pixel_stride].reshape(height, width, pixel_stride)
    pixels[:, :, :3] = frame.transpose(1, 2, 0)
    pixels[:, :, 3] = 1.0
    buffers[layout["SHARED"]].to_device(start * 2, height * row_stride * 2)


def bind_buffers(run, payloads):
    for index, buffer in enumerate(buffer for frame in payloads for buffer in frame):
        run.set_arg(index, buffer.handle(0, buffer.nbytes))


def dispatch(run):
    start = perf_counter_ns()
    run.start()
    if run.wait(2500) != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError("XDNA did not complete the frame command")
    return (perf_counter_ns() - start) / 1e6


def compare_masks(payloads, layout, reference):
    height, width = layout["HEIGHT"], layout["WIDTH"]
    for buffers, expected in zip(payloads, reference, strict=True):
        output = buffers[layout["OUTPUT"]]
        output.from_device(0, output.nbytes)
        alpha = output.host_bytes.view(ml_dtypes.bfloat16).reshape(height, width).astype(np.float32)
        np.testing.assert_array_equal(alpha, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "mlir", "layout", "weights", "input", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--entry")
    parser.add_argument("--alternate", action="store_true", help="Also run the same frames singly in the paired context")
    args = parser.parse_args()
    if args.first < 0 or args.samples < 1:
        parser.error("Frame index and sample count are out of range")

    separate_single = "aie.runtime_sequence @compose_sequence_shared_weights(" in args.mlir.read_text()
    default_single = "compose_sequence_shared_weights" if separate_single else "compose_sequence"
    entry = args.entry or default_single
    alias = re.fullmatch(r"compose_pair_shared_weights_(\d+)", entry)
    has_weight_argument = alias or entry.endswith("_shared_weights")
    sizes = argument_sizes(args.mlir, entry)
    shared_weights = sizes.pop() if has_weight_argument else None
    if alias and shared_weights != int(alias[1]):
        raise ValueError("The pair entry name and weight argument disagree")
    batch_size, leftover = divmod(len(sizes), 11)
    if not batch_size or leftover or sizes != sizes[:11] * batch_size:
        raise ValueError("Unexpected frame argument layout")
    layout, markers = read_layout(args.layout)
    height, width = layout["HEIGHT"], layout["WIDTH"]
    frames = np.fromfile(args.input, dtype="<f4").reshape(-1, 3, height, width)
    reference = np.fromfile(args.reference, dtype="<f4").reshape(-1, height, width)
    weights = np.fromfile(args.weights, dtype=np.uint8)
    valid_weights = weights.size == shared_weights * 2 if shared_weights else weights.size < sizes[0] * 2
    if len(frames) != len(reference) or args.first + batch_size > len(frames) or not valid_weights:
        raise ValueError("Mismatched test fixtures or weight buffer")
    if args.verify_all and (args.first or len(frames) % batch_size):
        raise ValueError("The fixture must contain complete batches starting at the first frame")
    if args.alternate and (batch_size != 2 or not args.verify_all):
        parser.error("--alternate requires a paired entry and --verify-all")

    device = pyxrt.device(0)
    elf = pyxrt.elf(str(args.image))
    context = pyxrt.hw_context(device, elf)
    kernel = pyxrt.ext.kernel(context, f"program_configuration:{entry}")
    run = pyxrt.run(kernel)
    payloads = []
    for index, frame in enumerate(frames[args.first:args.first + batch_size]):
        frame_sizes = sizes[:11]
        frame_weights = None if shared_weights else weights
        if alias and index == 0:
            frame_sizes[0] += shared_weights
            frame_weights = weights
        payloads.append(buffers_for_frame(device, frame_sizes, layout, markers, frame_weights, frame))
    bind_buffers(run, payloads)
    if alias:
        work = payloads[0][0]
        offset = sizes[0] * 2
        weight_handle = work.handle(offset, weights.size)
        assert weight_handle.address() == work.handle(0, work.nbytes).address() + offset
        run.set_arg(0, work.handle(0, offset))
    elif shared_weights:
        weight_buffer = XrtTransport(device, weights.size, pyxrt.bo.host_only, 0)
        weight_buffer.host_bytes[:] = weights
        weight_buffer.to_device(0, weights.size)
        weight_handle = weight_buffer.handle(0, weights.size)
    if shared_weights:
        run.set_arg(len(sizes), weight_handle)
    if args.alternate:
        single_entry = default_single if alias else entry.replace("compose_pair", "compose_sequence")
        single_kernel = pyxrt.ext.kernel(context, f"program_configuration:{single_entry}")
        single_payloads = [payloads[0]] * batch_size if alias else payloads
        single_runs = [pyxrt.run(single_kernel) for _ in single_payloads]
        for single_run, buffers in zip(single_runs, single_payloads, strict=True):
            bind_buffers(single_run, (buffers,))
            if alias and separate_single:
                single_run.set_arg(0, work.handle(0, offset))
                single_run.set_arg(11, weight_handle)
            elif shared_weights and not alias:
                single_run.set_arg(11, weight_handle)

    for _ in range(5):
        dispatch(run)
    if args.verify_all:
        times = []
        for first in range(0, len(frames), batch_size):
            last = first + batch_size
            for buffers, frame in zip(payloads, frames[first:last], strict=True):
                write_frame(buffers, layout, frame)
            times.append(dispatch(run))
            compare_masks(payloads, layout, reference[first:last])
            if args.alternate:
                for single_run, buffers, frame, expected in zip(
                    single_runs, single_payloads, frames[first:last], reference[first:last], strict=True
                ):
                    if alias:
                        write_frame(buffers, layout, frame)
                    dispatch(single_run)
                    compare_masks((buffers,), layout, (expected,))
    else:
        times = [dispatch(run) for _ in range(args.samples)]
        compare_masks(payloads, layout, reference[args.first:args.first + batch_size])
    if alias:
        work.from_device(offset, weights.size)
        np.testing.assert_array_equal(work.host_bytes[offset:], weights)

    p50 = float(np.median(times))
    print(json.dumps({"batch_size": batch_size, "samples": len(times),
                      "verified_masks": len(frames) if args.verify_all else batch_size, "p50_ms": p50,
                      "verified_single_masks": len(frames) if args.alternate else 0,
                      "p95_ms": float(np.percentile(times, 95)), "frames_per_second_at_p50": batch_size * 1000 / p50}))


if __name__ == "__main__":
    main()
