"""Native pointwise, half-pixel resize and depthwise branches for MLFF8x."""
from dataclasses import dataclass
from math import prod

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel,
                      Lock, ObjectFifo, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_pack import pack, panel_sizes
from coarse_project import packed_source_digest
from design import HERE, tensor
from mlff8_tail import ACTIVE, BRANCH, C, FRAME, H, INPUT_SIZE, W
from panel_dma import fill_panels, receive_panel, upload_panels
from strip_dma import make_strip_ingress

BLOCK, ROWS, LANES = 8, 2, 4
PATCHES, STRIPES = W // BLOCK, H // (ROWS * LANES)
HIGH = (H + 2, W + 2, 256)
LOW = (H // 2 + 2, W // 2 + 2, 96)
DPP = (H // 8, W // 8, 256)
PLANES = (HIGH, LOW, DPP)
OFFSETS = (0, prod(HIGH), prod(HIGH) + prod(LOW))
SOURCE_SIZE = sum(map(prod, PLANES))
WEIGHT_FILE = HERE / "mlff8-front-weights.npz"
PACK_PANELS = 64


@dataclass(frozen=True)
class Branch:
    name: str
    frame: tuple[int, int, int]
    offset: int
    window_y: int
    window_x: int
    scale: int
    stack: int

    @property
    def channels(self):
        return self.frame[2]

    @property
    def stride(self):
        return self.frame[1] * self.channels

    @property
    def window(self):
        return self.window_y * self.window_x * self.channels


BRANCHES = (Branch("high", HIGH, OFFSETS[0], 4, 10, 1, 9216),
            Branch("low", LOW, OFFSETS[1], 3, 6, 2, 12800),
            Branch("dpp", DPP, OFFSETS[2], DPP[0], DPP[1], 8, 9216))


def resize_coefficients(scale):
    # All four products are exact in BF16 for these powers of two.
    q = ((2 * np.arange(scale) + 1 - scale) % (2 * scale)) / (2.0 * scale)
    return [w for y in q for x in q for w in ((1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x)]


def coefficients():
    model = onnx.load(HERE.parent / "mean-only.onnx")
    init = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    nodes = {n.name: n for n in model.graph.node}
    pw, dw = [], []
    for index, spec in enumerate(BRANCHES):
        def conv(kind, expected):
            name = f"/mlff8x/{kind}.{index}/_conv/Conv"
            weight, bias = [init[k] for k in nodes[name].input[1:]]
            if weight.shape != expected or bias.shape != (BRANCH,):
                raise ValueError(f"Unexpected coefficients for {name}")
            return weight, bias

        weights, bias = conv("pwconvs", (BRANCH, spec.channels, 1, 1))
        panels = weights.reshape(12, 8, spec.channels // 8, 8).transpose(0, 2, 1, 3).reshape(12, -1)
        vector_bias = np.tile(bias.reshape(12, 8), (1, 8))
        pw.append(np.concatenate((panels, vector_bias), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16))
        weights, bias = conv("dwconvs", (BRANCH, 1, 3, 3))
        dw.append(np.concatenate((weights.reshape(BRANCH, 9).T.ravel(), bias, resize_coefficients(spec.scale)))
                   .astype(ml_dtypes.bfloat16).view(np.uint16))
    return pw, dw


def pack_weights():
    set_current_device(from_name("npu2", n_cols=1))
    size_in, size_out = panel_sizes(PACK_PANELS)
    run = pack.specialize(source=tensor(size_in), destination=tensor(size_out),
                          panels=PACK_PANELS, object_file="mlff8_front_pack.o")
    target = iron.zeros(size_out, dtype=np.uint16, device="npu")
    pw, _ = coefficients()
    values = {}
    for spec, panels in zip(BRANCHES, pw):
        used = spec.channels // 8 * 36
        stride = (64 + used + 63) // 64 * 64
        result = []
        for left, right in zip(panels[::2], panels[1::2]):
            def pad(chunk):
                return np.pad(chunk[:-64], (0, 32 * 64 - (len(chunk) - 64)))
            bias = np.concatenate((left[-64:], right[-64:]))
            source = iron.tensor(np.concatenate((bias, pad(left), pad(right))), device="npu")
            run(source, target)
            target.to("cpu")
            packed = target.numpy()
            np.testing.assert_array_equal(packed[:128], bias)
            for index, group in enumerate((left, right)):
                offset = 128 + index * 32 * 36
                payload = packed[offset:offset + used]
                if not payload.any():
                    raise ValueError("Native BFP packer returned an empty pointwise matrix")
                result.append(np.pad(np.concatenate((group[-64:], payload)), (0, stride - 64 - used)))
        values[spec.name] = np.concatenate((*result, np.zeros(64, dtype=np.uint16)))
    np.savez(WEIGHT_FILE, **values, source_sha256=packed_source_digest([p.ravel() for p in pw]))


def load_pointwise(pw):
    with np.load(WEIGHT_FILE, allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest([p.ravel() for p in pw]):
            raise ValueError("Stale MLFF8x pointwise weights")
        return [archive[spec.name] for spec in BRANCHES]


def front_weight_payload():
    return np.concatenate(load_pointwise(coefficients()[0])[:2])


def make_configuration(source, destination, *, columns=(4, 3, 1), keep_high=False, broadcast_dpp=False,
                       weight_source=None, weight_offset=0, weight_volume=0):
    if sum(columns) != 8 or len(columns) != 3 or any(c < 1 or c > STRIPES for c in columns):
        raise ValueError("Each branch requires one to four columns, with eight in total")
    pw, dw = coefficients()
    packed = load_pointwise(pw)
    routes, programs, workers, ingress, egress, schedule = [], [], [], [], [], []
    uploads, regions = [], []
    result_count = BLOCK * ROWS * BRANCH
    object_file = str(HERE / "mlff8_front.o")

    def branch(data, loaded, room, out, w, d, calculate, first, end, weight_ready, *scratch):
        if weight_ready is not None:
            weight_ready.acquire()
        ty = IntegerType.get_signless(32)
        for y in range_(first, end, ROWS * LANES):
            for x in range_(0, W, BLOCK):
                loaded.acquire()
                target = out.acquire(1)
                calculate(data, target, w, d, arith.index_cast(ty, y), arith.index_cast(ty, x), *scratch)
                room.release()
                out.release(1)

    def dpp_rows(out, dw, calculate, window, first, end):
        ty = IntegerType.get_signless(32)
        for y in range_(first, end, ROWS * LANES):
            for x in range_(0, W, BLOCK):
                target = out.acquire(1)
                calculate(window, target, dw, arith.index_cast(ty, y), arith.index_cast(ty, x))
                out.release(1)

    def branch_dpp(feed, out, w, d, warm, calculate, window, first, end):
        raw = feed.acquire(1)
        warm(raw, window, w)
        feed.release(1)
        dpp_rows(out, d, calculate, window, first, end)

    def dpp_producer(feed, out, w, d, warm, calculate, window, ready, completed, first, end):
        raw = feed.acquire(1)
        warm(raw, window, w)
        feed.release(1)
        ready.release()
        dpp_rows(out, d, calculate, window, first, end)
        completed.acquire()

    def dpp_consumer(out, d, calculate, window, ready, room, first, end):
        ready.acquire()
        dpp_rows(out, d, calculate, window, first, end)
        room.release()

    column = 0
    for plane, (spec, count, w, d) in enumerate(zip(BRANCHES, columns, packed, dw)):
        is_dpp = spec.name == "dpp"
        dpp_size = spec.window_y * spec.window_x * BRANCH
        retained = keep_high and spec.name == "high"
        working_size = spec.window_y * spec.window_x * BRANCH
        branch_tiles = [[Tile(col, 2 + lane) for lane in range(LANES)]
                        for col in range(column, column + count)]
        delivery = None
        if is_dpp:
            warm = Kernel("ppmatting_mlff8_dpp_pw", object_file, [tensor(spec.window), tensor(dpp_size), tensor(len(w))])
            compute = Kernel("ppmatting_mlff8_dpp_resize", object_file,
                             [tensor(dpp_size), tensor(result_count), tensor(len(d)), np.int32, np.int32])
        else:
            signature = [tensor(spec.window), tensor(result_count), tensor(len(w)), tensor(len(d)), np.int32, np.int32]
            if retained:
                signature.append(tensor(working_size))
            name = "high_cached" if retained else spec.name
            compute = Kernel(f"ppmatting_mlff8_{name}", object_file, signature)
        for i in range(count):
            first, last = i * STRIPES // count, (i + 1) * STRIPES // count
            shim = Tile(column, 0, tile_type=AIETileType.ShimNOCTile)
            mem = Tile(column, 1)
            tiles = branch_tiles[i]
            if weight_source is not None and not is_dpp and i == 0:
                upload, (delivery,), channels = upload_panels(
                    shim, mem, [sum(branch_tiles, [])], w.size, f"mlff8_front_weights_{plane}",
                    first_delivery=4,
                )
                routes.extend((upload, delivery))
                programs.append(TileDma(mem, channels))
                uploads.append(upload)
                regions.append((weight_offset, w.size))
                weight_offset += w.size
            result = ObjectFifo(tensor(LANES * result_count), depth=2, name=f"mlff8_front_out_{column}")
            outs = result.prod().join([lane * result_count for lane in range(LANES)], tile=mem,
                                      obj_types=[tensor(result_count)] * LANES, depths=[1] * LANES)
            if is_dpp:
                feed = ObjectFifo(tensor(spec.window), depth=1, name=f"mlff8_dpp_input_{column}")
                ingress.append(feed.prod(tile=shim))
                if broadcast_dpp:
                    slots = [[feed.cons()]]
                    send = Flow(tiles[0], tiles[1:], src_channel=1, dst_channel=0)
                    routes.append(send)
                else:
                    slots = [[feed.cons()] for _ in tiles]
            else:
                port, paths, dmas, slots = make_strip_ingress(
                    shim, mem, tiles, name=f"mlff8_front_{column}", stride=spec.stride,
                    window_height=spec.window_y, window_width=spec.window_x * spec.channels,
                    y_step=ROWS // spec.scale, x_step=BLOCK // spec.scale * spec.channels,
                    windows=PATCHES, pixel_width=spec.channels if spec.window_x * spec.channels // 2 > 1023 else None,
                )
                ingress.append(port)
                routes.extend(paths)
                programs.extend(dmas)
            for lane, tile in enumerate(tiles):
                dbuf = Buffer(initial_value=d, tile=tile, name=f"mlff8_dw_{column}_{lane}")
                start_y = (first * LANES + lane) * ROWS
                end_y = start_y + (last - first) * LANES * ROWS
                target = outs[lane].prod()
                if is_dpp:
                    cache = Buffer(tensor(dpp_size), tile=tile, name=f"mlff8_prepared_dpp_{column}_{lane}")
                    if broadcast_dpp and lane > 0:
                        room, ready = Lock(tile, init=1), Lock(tile)
                        programs.append(TileDma(tile, [DmaChannel(DMAChannelDir.S2MM, send.endpoint(tile), [
                            Bd(cache, acquires=[Acquire(room)], releases=[Release(ready)])
                        ])]))
                        fn, args = dpp_consumer, [target, dbuf, compute, cache, ready, room]
                    else:
                        wbuf = Buffer(initial_value=w, tile=tile, name=f"mlff8_pw_{column}_{lane}")
                        args = [*slots[lane], target, wbuf, dbuf, warm, compute, cache]
                        if broadcast_dpp:
                            ready, complete = Lock(tile), Lock(tile)
                            programs.append(TileDma(tile, [DmaChannel(DMAChannelDir.MM2S, send.endpoint(tile), [
                                Bd(cache, acquires=[Acquire(ready)], releases=[Release(complete)])
                            ])]))
                            fn = dpp_producer
                            args.extend((ready, complete))
                        else:
                            fn = branch_dpp
                    stack = spec.stack
                    args.extend((start_y, end_y))
                else:
                    wbuf, weight_ready, channels = receive_panel(tile, delivery, w, f"mlff8_pw_{column}_{lane}")
                    if channels:
                        programs.append(TileDma(tile, channels))
                    fn = branch
                    args = [*slots[lane], target, wbuf, dbuf, compute, start_y, end_y, weight_ready]
                    stack = spec.stack
                    if retained:
                        args.append(Buffer(tensor(working_size), tile=tile, name=f"mlff8_high_work_{column}_{lane}"))
                        stack = 1536
                workers.append(Worker(fn, args, tile=tile, stack_size=stack, name=f"mlff8_front_{column}_{lane}"))
            egress.append(result.cons(tile=shim))
            schedule.append((plane, spec, first, last))
            column += 1

    def transfer(src, dst, weight_buffer, ports):
        group = TaskGroup()
        fill_panels(ports[16:], regions, weight_buffer, weight_volume, group)
        for col, (plane, spec, first, last) in enumerate(schedule):
            if spec.name == "dpp":
                tap = TensorAccessPattern((1, SOURCE_SIZE), spec.offset, [1, 1, 1, prod(DPP)], [0, 0, 0, 1])
                ports[col].fill(src, tap=tap, group=group)
            for stripe in range(first, last):
                start = stripe * ROWS * LANES
                dest = ((start + 3) * FRAME[1] + 3) * C + plane * BRANCH
                # Two output rows per lane are already contiguous in the drain.
                scatter = TensorAccessPattern((1, INPUT_SIZE), dest,
                            [PATCHES, LANES * ROWS, BLOCK, BRANCH], [BLOCK * C, FRAME[1] * C, C, 1])
                ports[8 + col].drain(dst, tap=scatter, group=group, wait=True)
                if spec.name != "dpp":
                    span = spec.window_y + (LANES - 1) * ROWS // spec.scale
                    tap = TensorAccessPattern((1, SOURCE_SIZE), spec.offset + start // spec.scale * spec.stride,
                                                [1, 1, 1, span * spec.stride], [0, 0, 0, 1])
                    ports[col].fill(src, tap=tap, group=group)
        group.finish()

    def sequence(src, dst, *ports):
        transfer(src, dst, None, ports)

    def sequence_dma(src, dst, weight_buffer, *ports):
        transfer(src, dst, weight_buffer, ports)

    entries = [source, destination] if weight_source is None else [source, destination, weight_source]
    runtime = Runtime(sequence if weight_source is None else sequence_dma, [*entries, *ingress, *egress, *uploads],
                      name="mlff8_front", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    return DeviceConfiguration("mlff8_front_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


if __name__ == "__main__":
    pack_weights()
