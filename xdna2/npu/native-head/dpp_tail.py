"""DPP bilinear residual merge and output projection on XDNA 2."""
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import prod

import aie.iron as iron
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel,
                      Lock, ObjectFifo, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
from mlff16_front import pack_pointwise
from panel_dma import receive_panel, upload_panels
import mlff8_front

CHANNELS, LANES, SLICE = 256, 4, 64
H, W = 4, 7
PIXELS = H * W
GRIDS = (6, 4, 2)
TOTAL_PIXELS = PIXELS + sum(grid * grid for grid in GRIDS)
SOURCE_SIZE = TOTAL_PIXELS * CHANNELS
WEIGHT_FILE = HERE / "dpp-tail-weights.npz"
MID = "/dpp/conv_mid/_conv/Conv_output_0"
RESIDUALS = tuple(f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/Add_1_output_0" for i in (2, 1, 0))
OUTPUT = "/dpp/conv_out/Relu_output_0"


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    node = next(n for n in graph.node if n.name == "/dpp/conv_out/_conv/Conv")
    weight, bias = [values[k] for k in node.input[1:]]
    if weight.shape != (256, 256, 1, 1) or bias.shape != (256,):
        raise ValueError("Unexpected DPP output coefficients")
    p = weight.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(32, -1)
    b = np.tile(bias.reshape(32, 8), (1, 8))
    return np.concatenate((b, p), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16)


def pack_weights():
    weights = coefficients()
    packed = pack_pointwise({"output": weights}, {"output": LANES}, 64, "mlff8_front_pack.o")
    np.savez(WEIGHT_FILE, **packed, source_sha256=packed_source_digest([weights.ravel()]))


def samples(compact=False):
    def axis(index, out_size, in_size):
        point = Fraction((2 * index + 1) * in_size - out_size, 2 * out_size)
        left = point.numerator // point.denominator
        t = point - left
        return [(max(0, min(in_size - 1, left)), 1 - t),
                (max(0, min(in_size - 1, left + 1)), t)]

    offsets, coefficients, bounds = [], [], [0]
    for y in range(H):
        for x in range(W):
            start = PIXELS
            for grid in GRIDS:
                contributions = {}
                for iy, wy in axis(y, H, grid):
                    for ix, wx in axis(x, W, grid):
                        offset = start + iy * grid + ix
                        weight = wy * wx
                        if compact:
                            contributions[offset] = contributions.get(offset, 0) + weight
                        else:
                            offsets.append(offset)
                            coefficients.append(float(weight))
                if compact:
                    for offset, weight in contributions.items():
                        if weight:
                            offsets.append(offset)
                            coefficients.append(float(weight))
                start += grid * grid
            bounds.append(len(offsets))
    return (np.array(offsets, dtype=np.uint16),
            np.array(coefficients, dtype=ml_dtypes.bfloat16).view(np.uint16),
            np.array(bounds, dtype=np.uint16))


def merger(source, ready, room, output, output_room, output_ready, index, coeff, bounds, kernel):
    ready.acquire()
    output_room.acquire()
    kernel(source, output, index, coeff, bounds)
    room.release()
    output_ready.release()


def projector(source, ready, room, output, weights, kernel, weight_ready):
    if weight_ready is not None:
        weight_ready.acquire()
    ready.acquire()
    target = output.acquire(1)
    kernel(source, target, weights)
    room.release()
    output.release(1)


def load_output_weights():
    with np.load(WEIGHT_FILE, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([coefficients().ravel()]):
            raise ValueError("Stale DPP output weights")
        return np.stack([f[f"output{i}"] for i in range(LANES)])


@dataclass(frozen=True)
class DppTailSchedule:
    workers: list[Worker]
    routes: list[Flow]
    dmas: list[TileDma]
    ports: tuple
    start_transfer: Callable[..., TaskGroup]


def make_schedule(*, trace_size=0, source_size=SOURCE_SIZE, compact=False, fixed=False,
                  first_column=0, weight_offset=None, weight_volume=0):
    packed = load_output_weights()
    if fixed and not compact:
        raise ValueError("Fixed DPP merge uses the compact interpolation map")
    idx, coeff, bounds = samples(compact)
    part_in, part_out = TOTAL_PIXELS * SLICE, PIXELS * SLICE
    workers, routes, dmas = [], [], []
    column0, column1 = first_column, first_column + 1
    shim0 = Tile(column0, 0, tile_type=AIETileType.ShimNOCTile)
    shim1 = Tile(column1, 0, tile_type=AIETileType.ShimNOCTile)
    gather, drain = Tile(column0, 1), Tile(column1, 1)
    mergers = [Tile(column0, row) for row in range(2, 6)]
    projectors = [Tile(column1, row) for row in range(2, 6)]
    raw = Buffer(np.ndarray[(SOURCE_SIZE // 2,), np.dtype[np.uint32]], tile=gather, name="dpp_merge_raw")
    merged = Buffer(np.ndarray[(PIXELS * CHANNELS // 2,), np.dtype[np.uint32]], tile=gather, name="dpp_merged")
    merge_input = Flow(shim0, gather, src_channel=0, dst_channel=4, shim_symbol="dpp_merge_input")
    send_all = Flow(gather, projectors, src_channel=4, dst_channel=0)
    routes.extend((merge_input, send_all))
    raw_free, raw_ready = Lock(gather, init=LANES), Lock(gather)
    joined, empty = Lock(gather), Lock(gather, init=LANES)
    channels = [DmaChannel(DMAChannelDir.S2MM, merge_input.endpoint(gather), [
        Bd(raw, acquires=[Acquire(raw_free, LANES)], releases=[Release(raw_ready, LANES)])
    ]), DmaChannel(DMAChannelDir.MM2S, send_all.endpoint(gather), [
        Bd(merged, acquires=[Acquire(joined, LANES)], releases=[Release(empty, LANES)])
    ])]
    trace = "_trace" if trace_size else ""
    version = "_fixed" if fixed else "_compact" if compact else ""
    merge = Kernel("ppmatting_dpp_merge", str(HERE / f"dpp_tail{version}{trace}.o"),
                   [tensor(part_in), tensor(part_out), tensor(len(idx)), tensor(len(coeff)), tensor(len(bounds))])
    project = Kernel("ppmatting_dpp_output", str(HERE / "dpp_projection.o"),
                     [tensor(PIXELS * CHANNELS), tensor(part_out), tensor(len(packed[0]))])
    output = ObjectFifo(tensor(PIXELS * CHANNELS), depth=2, name="dpp_out")
    slices = output.prod().join([i * part_out for i in range(LANES)], tile=drain,
                                obj_types=[tensor(part_out)] * LANES, depths=[1] * LANES)
    egress = output.cons(tile=shim1)
    deliveries = [None] * LANES
    ports = (merge_input, egress)
    if weight_offset is not None:
        weights_in, deliveries, weight_dma = upload_panels(
            shim1, drain, [[tile] for tile in projectors], packed.shape[1], "dpp_output_weights",
        )
        routes.extend((weights_in, *deliveries))
        dmas.append(TileDma(drain, weight_dma))
        ports += (weights_in,)
    # The memory tile emits NHWC input once and scatters the result directly to the decoder.
    for i, (left, right) in enumerate(zip(mergers, projectors)):
        send = Flow(gather, left, src_channel=i, dst_channel=0)
        returned = Flow(left, gather, src_channel=0, dst_channel=i)
        routes.extend((send, returned))
        # MemTile DMA addresses words. The buffer types are BF16 and these taps count word pairs.
        inp = TensorAccessPattern((1, SOURCE_SIZE // 2), i * SLICE // 2, [1, 1, TOTAL_PIXELS, SLICE // 2],
                                  [0, 0, CHANNELS // 2, 1])
        out = TensorAccessPattern((1, PIXELS * CHANNELS // 2), i * SLICE // 2,
                                  [1, 1, PIXELS, SLICE // 2], [0, 0, CHANNELS // 2, 1])
        channels.extend((
            DmaChannel(DMAChannelDir.MM2S, send.endpoint(gather), [
                Bd(raw, tap=inp, acquires=[Acquire(raw_ready)], releases=[Release(raw_free)])
            ]),
            DmaChannel(DMAChannelDir.S2MM, returned.endpoint(gather), [
                Bd(merged, tap=out, acquires=[Acquire(empty)], releases=[Release(joined)])
            ]),
        ))
        src = Buffer(tensor(part_in), tile=left, name=f"dpp_merge_raw_{i}")
        dst = Buffer(tensor(part_out), tile=left, name=f"dpp_merge_slice_{i}")
        room, ready, done, output_room = Lock(left, init=1), Lock(left), Lock(left), Lock(left, init=1)
        dmas.append(TileDma(left, [
            DmaChannel(DMAChannelDir.S2MM, send.endpoint(left), [
                Bd(src, acquires=[Acquire(room)], releases=[Release(ready)])
            ]),
            DmaChannel(DMAChannelDir.MM2S, returned.endpoint(left), [
                Bd(dst, acquires=[Acquire(done)], releases=[Release(output_room)])
            ]),
        ]))
        index = Buffer(initial_value=idx, tile=left, name=f"dpp_resize_index_{i}")
        weights = Buffer(initial_value=coeff, tile=left, name=f"dpp_resize_mixes_{i}")
        ranges = Buffer(initial_value=bounds, tile=left, name=f"dpp_resize_tap_bounds_{i}")
        workers.append(Worker(merger, [src, ready, room, dst, output_room, done, index, weights, ranges, merge],
                              tile=left, stack_size=2048, name=f"dpp_merge_{i}"))
        cache = Buffer(tensor(PIXELS * CHANNELS), tile=right, name=f"dpp_project_src_{i}")
        idle, full = Lock(right, init=1), Lock(right)
        params, weight_ready, weight_dma = receive_panel(
            right, deliveries[i], packed[i], f"dpp_projection_weight_{i}",
        )
        dmas.append(TileDma(right, [DmaChannel(DMAChannelDir.S2MM, send_all.endpoint(right), [
            Bd(cache, acquires=[Acquire(idle)], releases=[Release(full)])
        ]), *weight_dma]))
        workers.append(Worker(projector, [cache, full, idle, slices[i].prod(), params, project, weight_ready],
                              tile=right, stack_size=2560, name=f"dpp_projection_{i}"))
    dmas.append(TileDma(gather, channels))

    def start_transfer(raw_input, dst, ingress, result, weight_port=None):
        tasks = TaskGroup()
        read = TensorAccessPattern((1, source_size), 0, [1, 1, 1, SOURCE_SIZE], [0, 0, 0, 1])
        write = TensorAccessPattern((1, mlff8_front.SOURCE_SIZE), mlff8_front.OFFSETS[2],
                                    [LANES, 1, PIXELS, SLICE], [SLICE, 0, CHANNELS, 1])
        result.drain(dst, tap=write, group=tasks, wait=True)
        if weight_port is not None:
            tap = TensorAccessPattern((1, weight_volume), weight_offset, [1, 1, 1, packed.size], [0, 0, 0, 1])
            weight_port.fill(raw_input, tap=tap, group=tasks)
        ingress.fill(raw_input, tap=read, group=tasks)
        return tasks

    return DppTailSchedule(workers, routes, dmas, ports, start_transfer)


def make_configuration(source, destination, *, trace_size=0, source_size=SOURCE_SIZE, compact=False, fixed=False):
    schedule = make_schedule(trace_size=trace_size, source_size=source_size, compact=compact, fixed=fixed)

    def sequence(raw_input, dst, ingress, result):
        schedule.start_transfer(raw_input, dst, ingress, result).finish()

    rt = Runtime(sequence, [source, destination, *schedule.ports], name="dpp_tail", implicit_configure=False)
    for route in schedule.routes:
        rt.add_flow(route)
    for dma in schedule.dmas:
        rt.add_tile_dma(dma)
    config = DeviceConfiguration("dpp_tail_cfg", iron.get_current_device(), workers=schedule.workers, runtimes=[rt])
    if trace_size:
        from types import SimpleNamespace
        from aie.utils.trace.events import CoreEventAIE2P as Core, MemTileEventAIE2P as MemTile
        config.enable_trace(trace_size=trace_size,
                            workers=[schedule.workers[0], SimpleNamespace(tile=Tile(0, 1))],
                            coretile_events=[Core.INSTR_EVENT_0, Core.INSTR_EVENT_1, Core.MEMORY_STALL, Core.LOCK_STALL],
                            memtile_events=[MemTile.DMA_S2MM_SEL0_FINISHED_BD, MemTile.DMA_MM2S_SEL0_FINISHED_BD,
                                            MemTile.DMA_MM2S_SEL0_STREAM_BACKPRESSURE],
                            egress_shim_col=7)
    return config, rt


def emit_compact_layout():
    idx, _, bounds = samples(True)
    print("// Generated from the DPP half-pixel interpolation tables.")
    for name, values in (("DppOffsets", idx), ("DppBounds", bounds)):
        rows = [", ".join(map(str, values[i:i+16])) for i in range(0, len(values), 16)]
        print(f"constexpr int {name}[] = {{")
        print(",\n".join("    " + row for row in rows))
        print("};")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-compact-layout", action="store_true")
    if parser.parse_args().emit_compact_layout:
        emit_compact_layout()
    else:
        pack_weights()
