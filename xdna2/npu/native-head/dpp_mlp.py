"""DPP feed-forward blocks for the three attention grids."""
from itertools import accumulate

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel,
                      Lock, ObjectFifo, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
from dpp_tail import CHANNELS, GRIDS, LANES, PIXELS, SLICE, SOURCE_SIZE as TAIL_SIZE
from mlff16_front import pack_pointwise

EXPANDED = 2 * CHANNELS
WEIGHT_FILE = HERE / "dpp-mlp-weights.npz"
BRANCH_PIXELS = tuple(grid * grid for grid in GRIDS)
BRANCH_OUT = tuple(accumulate((PIXELS * CHANNELS, *(n * CHANNELS for n in BRANCH_PIXELS[:-1]))))
BRANCH_ACT = tuple(accumulate((TAIL_SIZE, *(n * EXPANDED for n in BRANCH_PIXELS[:-1]))))
RESIDUAL_START = TAIL_SIZE + sum(BRANCH_PIXELS) * EXPANDED
BRANCH_RESIDUAL = tuple(accumulate((RESIDUAL_START, *(n * CHANNELS for n in BRANCH_PIXELS[:-1]))))
SOURCE_SIZE = RESIDUAL_START + sum(BRANCH_PIXELS) * CHANNELS


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    nodes = {node.name: node for node in graph.node}
    pw, dw = {}, {}
    for i, grid in enumerate(reversed(GRIDS)):
        root = f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/mlp"
        for stage, dims in ((1, (512, 256)), (2, (256, 512))):
            out_size, in_size = dims
            node = nodes[f"{root}/fc{stage}/c/Conv"]
            w, b = [values[name] for name in node.input[1:]]
            if w.shape != (*dims, 1, 1) or b.shape != (out_size,):
                raise ValueError(f"Unexpected weights for {node.name}")
            panels = w.reshape(out_size // 8, 8, in_size // 8, 8).transpose(0, 2, 1, 3).reshape(out_size // 8, -1)
            pw[f"fc{stage}_{grid}_"] = np.concatenate((np.tile(b.reshape(-1, 8), (1, 8)), panels), axis=1
                                                       ).astype(ml_dtypes.bfloat16).view(np.uint16)
        node = nodes[f"{root}/dwconv/Conv"]
        w, b = [values[name] for name in node.input[1:]]
        if w.shape != (512, 1, 3, 3) or b.shape != (512,):
            raise ValueError(f"Unexpected weights for {node.name}")
        dw[grid] = [np.concatenate((a.ravel(), c)).astype(ml_dtypes.bfloat16).view(np.uint16)
                    for a, c in zip(np.split(w.reshape(512, 9).T, 8, axis=1), np.split(b, 8))]
    return pw, dw


def pack_weights():
    pw, _ = coefficients()
    parts = {name: 8 if name.startswith("fc1") else 4 for name in pw}
    packed = pack_pointwise(pw, parts, 64, "mlff8_front_pack.o")
    np.savez(WEIGHT_FILE, **packed, source_sha256=packed_source_digest([p.ravel() for p in pw.values()]))


def expand_rows(source, ready, room, expanded, pointwise, depthwise, out, pw, dw, grid):
    i32 = IntegerType.get_signless(32)
    for y in range_(grid):
        ready.acquire()
        pointwise(source, expanded, pw, arith.index_cast(i32, y))
        room.release()
    for y in range_(grid):
        dst = out.acquire(1)
        depthwise(expanded, dst, dw, arith.index_cast(i32, y))
        out.release(1)


def contract_rows(source, ready, room, residual, residual_ready, residual_room, out, weights, compute, grid):
    i32 = IntegerType.get_signless(32)
    residual_ready.acquire()
    for y in range_(grid):
        ready.acquire()
        dst = out.acquire(1)
        compute(source, dst, weights, residual, arith.index_cast(i32, y))
        room.release()
        out.release(1)
    residual_room.release()


def load_weights():
    pw, depthwise = coefficients()
    with np.load(WEIGHT_FILE, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([p.ravel() for p in pw.values()]):
            raise ValueError("Stale DPP MLP weights")
        packed = {key: f[key] for key in f.files if key != "source_sha256"}
    return packed, depthwise


def make_configuration(buffer, *, expand, broadcast=True):
    packed, depthwise = load_weights()
    workers, routes, dmas, ingress, egress = [], [], [], [], []
    name = "expand" if expand else "contract"
    activation_width = CHANNELS if expand else EXPANDED
    output_width = EXPANDED if expand else CHANNELS

    def receive(src, flow, tile):
        free, ready = Lock(tile, init=1), Lock(tile)
        dma = DmaChannel(DMAChannelDir.S2MM, flow.endpoint(tile), [
            Bd(src, acquires=[Acquire(free)], releases=[Release(ready)])
        ])
        return free, ready, dma

    for i, grid in enumerate(GRIDS):
        base = 2 * i
        shims = [Tile(base + j, 0, tile_type=AIETileType.ShimNOCTile) for j in range(2)]
        memory = [Tile(base + j, 1) for j in range(2)]
        out_cols = 2 if expand else 1
        rows = [[Tile(base + j, lane + 2) for lane in range(LANES)] for j in range(out_cols)]
        dtype_len = grid * activation_width
        row_len = grid * SLICE
        flat_chan = grid * grid * SLICE
        weights = [packed[f"fc{1 if expand else 2}_{grid}_{part}"] for part in range(LANES * out_cols)]
        obj = str(HERE / f"dpp_mlp_{grid}.o")
        if expand:
            pw_kernel = Kernel(f"ppmatting_dpp_expand_{grid}", obj,
                               [tensor(dtype_len), tensor(flat_chan), tensor(len(weights[0])), np.int32])
            dw_kernel = Kernel(f"ppmatting_dpp_depthwise_{grid}", obj,
                               [tensor(flat_chan), tensor(row_len), tensor(len(depthwise[grid][0])), np.int32])
        else:
            pw_kernel = Kernel(f"ppmatting_dpp_contract_{grid}", obj,
                               [tensor(dtype_len), tensor(row_len), tensor(len(weights[0])), tensor(flat_chan), np.int32])
        src_offset = BRANCH_RESIDUAL[i] if expand else BRANCH_ACT[i]
        if expand and not broadcast:
            sources = [Flow(shim, tiles, src_channel=0, dst_channel=0, shim_symbol=f"dpp_expand_in_{grid}_{j}")
                       for j, (shim, tiles) in enumerate(zip(shims, rows))]
        else:
            source = Flow(shims[0], sum(rows, []), src_channel=0, dst_channel=0, shim_symbol=f"dpp_{name}_in_{grid}")
            sources = [source] * out_cols
        for flow in dict.fromkeys(sources):
            routes.append(flow)
            ingress.append((flow, src_offset, grid * dtype_len))
        if not expand:
            # The residual is read once then partitioned by channel in MemTile SRAM.
            dram = Flow(shims[1], memory[1], src_channel=0, dst_channel=4, shim_symbol=f"dpp_residual_{grid}")
            routes.append(dram)
            ingress.append((dram, BRANCH_RESIDUAL[i], grid * grid * CHANNELS))
            words = grid * grid * CHANNELS // 2
            slab = Buffer(np.ndarray[(words,), np.dtype[np.uint32]], tile=memory[1], name=f"dpp_prior_{grid}")
            free, available = Lock(memory[1], init=LANES), Lock(memory[1])
            scatter = [DmaChannel(DMAChannelDir.S2MM, dram.endpoint(memory[1]), [
                Bd(slab, acquires=[Acquire(free, LANES)], releases=[Release(available, LANES)])
            ])]
        for j, tiles in enumerate(rows):
            out = ObjectFifo(tensor(LANES * row_len), depth=2, name=f"dpp_{name}_out_{grid}_{j}")
            producers = out.prod().join([k * row_len for k in range(LANES)], tile=memory[j],
                                        obj_types=[tensor(row_len)] * LANES, depths=[1] * LANES)
            dst_offset = BRANCH_ACT[i] if expand else BRANCH_OUT[i]
            egress.append((out.cons(tile=shims[j]), dst_offset + j * LANES * SLICE, grid))
            for lane, tile in enumerate(tiles):
                part = LANES * j + lane
                src = Buffer(tensor(dtype_len), tile=tile, name=f"dpp_{name}_src_{grid}_{part}")
                room, ready, channel = receive(src, sources[j], tile)
                params = Buffer(initial_value=weights[part], tile=tile, name=f"dpp_{name}_weights_{grid}_{part}")
                if expand:
                    tile_cache = Buffer(tensor(flat_chan), tile=tile, name=f"dpp_expand_cache_{grid}_{part}")
                    dw = Buffer(initial_value=depthwise[grid][part], tile=tile, name=f"dpp_expand_dw_{grid}_{part}")
                    args = [src, ready, room, tile_cache, pw_kernel, dw_kernel, producers[lane].prod(), params, dw, grid]
                    fn, stack, channels = expand_rows, 2048, [channel]
                else:
                    lane_input = Flow(memory[1], tile, src_channel=lane, dst_channel=1)
                    routes.append(lane_input)
                    tap = TensorAccessPattern((1, words), lane * SLICE // 2, [1, 1, grid * grid, SLICE // 2],
                                              [0, 0, CHANNELS // 2, 1])
                    scatter.append(DmaChannel(DMAChannelDir.MM2S, lane_input.endpoint(memory[1]), [
                        Bd(slab, tap=tap, acquires=[Acquire(available)], releases=[Release(free)])
                    ]))
                    prior = Buffer(tensor(flat_chan), tile=tile, name=f"dpp_prior_slice_{grid}_{part}")
                    left_room, left_ready, left_dma = receive(prior, lane_input, tile)
                    args = [src, ready, room, prior, left_ready, left_room, producers[lane].prod(),
                            params, pw_kernel, grid]
                    fn, stack, channels = contract_rows, 2048, [channel, left_dma]
                dmas.append(TileDma(tile, channels))
                workers.append(Worker(fn, args, tile=tile, stack_size=stack, name=f"dpp_{name}_{grid}_{part}"))
        if not expand:
            dmas.append(TileDma(memory[1], scatter))

    def sequence(data, *ports):
        tasks = TaskGroup()
        for i, (_, offset, grid) in enumerate(egress):
            tap = TensorAccessPattern((1, SOURCE_SIZE), offset, [grid, LANES, grid, SLICE],
                                      [grid * output_width, SLICE, output_width, 1])
            ports[len(ingress) + i].drain(data, tap=tap, group=tasks, wait=True)
        for i, (_, offset, count) in enumerate(ingress):
            tap = TensorAccessPattern((1, SOURCE_SIZE), offset, [1, 1, 1, count], [0, 0, 0, 1])
            ports[i].fill(data, tap=tap, group=tasks)
        tasks.finish()

    rt = Runtime(sequence, [buffer, *(p for p, _, _ in ingress), *(p for p, _, _ in egress)],
                 name=f"dpp_{name}", implicit_configure=False)
    for route in routes:
        rt.add_flow(route)
    for dma in dmas:
        rt.add_tile_dma(dma)
    return DeviceConfiguration(f"dpp_{name}_cfg", iron.get_current_device(), workers=workers, runtimes=[rt]), rt


if __name__ == "__main__":
    pack_weights()
