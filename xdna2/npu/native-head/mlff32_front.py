"""MLFF32x pointwise and depthwise branches with direct neighboring L1 access."""
from math import prod

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel, Lock,
                      ObjectFifo, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
from mlff16_front import pack_pointwise
import mlff8_front
from mlff8_tail import MLFF32_FRAME

H, W, BLOCK = 8, 14, 7
HIGH = (H, W, 1024)
HIGH_PADDED = (H + 2, W + 2, HIGH[2])
PARTS = {"high": 8, "dpp": 4}
WEIGHT_FILE = HERE / "mlff32-front-weights.npz"
BRANCHES = (("high", range(4), HIGH), ("dpp", range(4, 6), mlff8_front.DPP))


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    init = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    pw, dw = {}, {}
    for i, (name, channels) in enumerate(zip(PARTS, (1024, 256))):
        node = nodes[f"/mlff32x/pwconvs.{i}/_conv/Conv"]
        weights, bias = [init[k] for k in node.input[1:]]
        if weights.shape != (256, channels, 1, 1) or bias.shape != (256,):
            raise ValueError(f"Unexpected coefficients for {node.name}")
        panels = weights.reshape(32, 8, channels // 8, 8).transpose(0, 2, 1, 3).reshape(32, -1)
        tiled_bias = np.tile(bias.reshape(32, 8), (1, 8))
        pw[name] = np.concatenate((tiled_bias, panels), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16)
        node = nodes[f"/mlff32x/dwconvs.{i}/_conv/Conv"]
        weights, bias = [init[k] for k in node.input[1:]]
        if weights.shape != (256, 1, 3, 3) or bias.shape != (256,):
            raise ValueError(f"Unexpected coefficients for {node.name}")
        resize = mlff8_front.resize_coefficients(2) if i else []
        split = np.split(weights.reshape(256, 9).T, PARTS[name], axis=1)
        dw[name] = [np.concatenate((matrix.ravel(), b, resize)).astype(ml_dtypes.bfloat16).view(np.uint16)
                    for matrix, b in zip(split, np.split(bias, PARTS[name]))]
    return pw, dw


def pack_weights():
    pw, _ = coefficients()
    values = pack_pointwise(pw, PARTS, 128, "mlff32_front_pack.o")
    np.savez(WEIGHT_FILE, **values, source_sha256=packed_source_digest([p.ravel() for p in pw.values()]))


def project_frame(source, ready, loaded_room, cache, ready_for_depthwise, cache_room,
                  weights, compute, chunks, weights_ready=None):
    if weights_ready is not None:
        weights_ready.acquire()
    cache_room.acquire()
    for i in range_(chunks):
        ready.acquire()
        compute(source, cache, weights, arith.index_cast(IntegerType.get_signless(32), i))
        loaded_room.release()
    ready_for_depthwise.release()


def depthwise_frame(cache, ready, room, result, weights, compute, *scratch):
    ready.acquire()
    output = result.acquire(1)
    compute(cache, output, weights, *scratch)
    room.release()
    result.release(1)


def load_weights():
    pw, dw = coefficients()
    with np.load(WEIGHT_FILE, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([p.ravel() for p in pw.values()]):
            raise ValueError("Stale MLFF32x pointwise weights")
        weights = {k: f[k] for k in f.files if k != "source_sha256"}

    return weights, dw


def weight_dma_payload(weights):
    return np.concatenate([weights[f"{name}{part}"] for name, columns, _ in BRANCHES
                           for part in range(2 * len(columns))])


def make_configuration(source, source8, destination, *, high_multicast=2, trace_size=0, output_frame=MLFF32_FRAME,
                       high_padded=False, weight_source=None, weight_offset=0, weight_volume=0,
                       dpp_schedule=None):
    if dpp_schedule is not None and weight_source is None:
        raise ValueError("The shared DPP schedule requires the native work buffer")
    weights, dw = load_weights()
    workers, routes, programs, ingress, egress, weight_inputs = [], [], [], [], [], []
    write_layout = []
    for name, columns, shape in BRANCHES:
        channels = 256 // PARTS[name]
        debug = "_trace" if trace_size and name == "high" else ""
        compute_obj = str(HERE / f"mlff32_{name}{debug}.o")
        raw_size = BLOCK * shape[2]
        chunks = shape[0] * shape[1] // BLOCK
        cache_size = BLOCK * chunks * channels
        result_size = H * W * channels
        scratch_size = (H + 2) * (W + 2) * channels
        weight_size = len(weights[f"{name}0"])
        dw_size = len(dw[name][0])
        pointwise = Kernel(f"ppmatting_mlff32_{name}_pw", compute_obj,
                           [tensor(raw_size), tensor(cache_size), tensor(weight_size), np.int32])
        dw_signature = [tensor(cache_size), tensor(result_size), tensor(dw_size)]
        if name == "dpp":
            dw_signature.append(tensor(scratch_size))
        depthwise = Kernel(f"ppmatting_mlff32_{name}_dw", compute_obj, dw_signature)
        emitters = {col: [Tile(col, 2), Tile(col, 4)] for col in columns}
        sinks_per_flow = min(len(columns), high_multicast)
        for col in columns:
            local = col - columns.start
            shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
            mem = Tile(col, 1)
            if name == "high" and col == (3 // sinks_per_flow) * sinks_per_flow:
                trace_ingress = shim
            if col == 3:
                trace_mem = mem
            if local % sinks_per_flow == 0:
                group = columns[local:local + sinks_per_flow]
                targets = [tile for target_col in group for tile in emitters[target_col]]
                conduit = Flow(shim, targets, src_channel=0, dst_channel=0, shim_symbol=f"mlff32_front_in_{col}")
                routes.append(conduit)
                ingress.append((name, conduit))
            result = ObjectFifo(tensor(2 * result_size), depth=1, name=f"mlff32_front_out_{col}")
            outs = result.prod().join([0, result_size], tile=mem,
                                      obj_types=[tensor(result_size)] * 2, depths=[1, 1])
            egress.append(result.cons(tile=shim))
            write_layout.append((channels, int(name == "dpp") * 256 + local * 2 * channels))
            if weight_source is not None:
                memory_type = np.ndarray[(weight_size,), np.dtype[np.uint32]]
                staged = Buffer(memory_type, tile=mem, name=f"mlff32_parameters_{col}")
                arrived, idle = Lock(mem), Lock(mem)
                upload = Flow(shim, mem, src_channel=1, dst_channel=5, shim_symbol=f"mlff32_parameters_in_{col}")
                routes.append(upload)
                weight_inputs.append((upload, weight_offset, 2 * weight_size))
                weight_offset += 2 * weight_size
                parameter_dmas = [DmaChannel(DMAChannelDir.S2MM, upload.endpoint(mem), [
                    Bd(staged, acquires=[Acquire(idle, 0, greater_equal=False)], releases=[Release(arrived, 2)])
                ])]
            for lane, producer in enumerate(emitters[col]):
                part = 2 * local + lane
                consumer = Tile(col, 3 + 2 * lane)
                raw = Buffer(tensor(raw_size), tile=producer, name=f"mlff32_front_input_{col}_{lane}")
                fill_room, loaded = Lock(producer, init=1), Lock(producer)
                producer_dmas = [DmaChannel(DMAChannelDir.S2MM, conduit.endpoint(producer), [
                    Bd(raw, acquires=[Acquire(fill_room)], releases=[Release(loaded)])
                ])]
                cache = Buffer(tensor(cache_size), tile=consumer, name=f"mlff32_projected_{col}_{lane}")
                cache_room, available = Lock(consumer, init=1), Lock(consumer)
                weight_ready = None
                weight_name = f"mlff32_pw_{col}_{lane}"
                if weight_source is None:
                    wbuf = Buffer(initial_value=weights[f"{name}{part}"], tile=producer, name=weight_name)
                else:
                    wbuf = Buffer(tensor(weight_size), tile=producer, name=weight_name)
                    weight_ready, neutral = Lock(producer), Lock(producer)
                    deliver = Flow(mem, producer, src_channel=lane + 1, dst_channel=1)
                    routes.append(deliver)
                    tap = TensorAccessPattern((1, weight_size), lane * weight_size // 2,
                                              [1, 1, 1, weight_size // 2], [0, 0, 0, 1])
                    parameter_dmas.append(DmaChannel(DMAChannelDir.MM2S, deliver.endpoint(mem), [
                        Bd(staged, tap=tap, acquires=[Acquire(arrived)], releases=[Release(idle, 0)])
                    ]))
                    producer_dmas.append(DmaChannel(DMAChannelDir.S2MM, deliver.endpoint(producer), [
                        Bd(wbuf, acquires=[Acquire(neutral, 0, greater_equal=False)], releases=[Release(weight_ready)])
                    ]))
                programs.append(TileDma(producer, producer_dmas))
                dbuf = Buffer(initial_value=dw[name][part], tile=consumer, name=f"mlff32_dw_{col}_{lane}")
                pw_args = [raw, loaded, fill_room, cache, available, cache_room, wbuf, pointwise, chunks, weight_ready]
                dw_args = [cache, available, cache_room, outs[lane].prod(), dbuf, depthwise]
                if name == "dpp":
                    dw_args.append(Buffer(tensor(scratch_size), tile=consumer, name=f"mlff32_resized_{col}_{lane}"))
                workers.append(Worker(project_frame, pw_args, tile=producer, stack_size=2048,
                                      name=f"mlff32_pointwise_{col}_{lane}"))
                workers.append(Worker(depthwise_frame, dw_args, tile=consumer, stack_size=4096,
                                      name=f"mlff32_depthwise_{col}_{lane}"))
            if weight_source is not None:
                programs.append(TileDma(mem, parameter_dmas))

    def transfer(high, raw8, result, weight_buffer, ports, upstream=None):
        delayed = []
        group = TaskGroup()
        pixel = output_frame[2]
        row = output_frame[1] * pixel
        for i, (channels, offset) in enumerate(write_layout):
            tap = TensorAccessPattern((1, prod(output_frame)), 3 * (row + pixel) + offset,
                                      [2, H, W, channels], [channels, row, pixel, 1])
            ports[len(ingress) + i].drain(result, tap=tap, group=group, wait=True)
        for i, (name, _) in enumerate(ingress):
            if name == "high":
                if high_padded:
                    pitch = HIGH_PADDED[1] * HIGH[2]
                    tap = TensorAccessPattern((1, prod(HIGH_PADDED)), pitch + HIGH[2],
                                              [1, H, 1, W * HIGH[2]], [0, pitch, 0, 1])
                else:
                    tap = TensorAccessPattern((1, prod(HIGH)), 0, [1, 1, 1, prod(HIGH)], [0, 0, 0, 1])
                ports[i].fill(high, tap=tap, group=group)
            else:
                tap = TensorAccessPattern((1, mlff8_front.SOURCE_SIZE), mlff8_front.OFFSETS[2],
                                          [1, 1, 1, prod(mlff8_front.DPP)], [0, 0, 0, 1])
                if upstream is None:
                    ports[i].fill(raw8, tap=tap, group=group)
                else:
                    delayed.append((ports[i], tap))
        for port, (_, offset, count) in zip(ports[len(ingress) + len(egress):], weight_inputs, strict=True):
            tap = TensorAccessPattern((1, weight_volume), offset, [1, 1, 1, count], [0, 0, 0, 1])
            port.fill(weight_buffer, tap=tap, group=group)
        if upstream is not None:
            upstream.finish()
            for port, tap in delayed:
                port.fill(raw8, tap=tap, group=group)
        group.finish()

    def sequence(high, raw8, result, *ports):
        transfer(high, raw8, result, None, ports)

    def sequence_dma(high, raw8, result, weights, *ports):
        transfer(high, raw8, result, weights, ports)

    arguments = [source, source8, destination] if weight_source is None else [source, source8, destination, weight_source]
    ports = [*(p for _, p in ingress), *egress, *(flow for flow, _, _ in weight_inputs)]
    if dpp_schedule is not None:
        routes.extend(dpp_schedule.routes)
        programs.extend(dpp_schedule.dmas)
        dpp_port_count = len(dpp_schedule.ports)

        def sequence_overlap(high, raw8, result, weights, *all_ports):
            upstream = dpp_schedule.start_transfer(weights, raw8, *all_ports[:dpp_port_count])
            transfer(high, raw8, result, weights, all_ports[dpp_port_count:], upstream=upstream)

        runtime = Runtime(sequence_overlap, [*arguments, *dpp_schedule.ports, *ports],
                          name="dpp_mlff32_front", implicit_configure=False)
        name = "dpp_mlff32_front_cfg"
        all_workers = [*dpp_schedule.workers, *workers]
    else:
        runtime = Runtime(sequence if weight_source is None else sequence_dma, [*arguments, *ports],
                          name="mlff32_front", implicit_configure=False)
        name = "mlff32_front_cfg"
        all_workers = workers
    for flow in routes:
        runtime.add_flow(flow)
    for program in programs:
        runtime.add_tile_dma(program)
    config = DeviceConfiguration(name, iron.get_current_device(), workers=all_workers, runtimes=[runtime])
    if trace_size:
        from types import SimpleNamespace
        from aie.utils.trace.events import CoreEventAIE2P as Core, MemEventAIE2P as Memory
        from aie.utils.trace.events import MemTileEventAIE2P as MemTile, ShimTileEventAIE2P as Shim

        config.enable_trace(
            trace_size=trace_size,
            workers=[workers[12], SimpleNamespace(tile=trace_mem), SimpleNamespace(tile=trace_ingress)],
            coretile_events=[Core.INSTR_EVENT_0, Core.INSTR_EVENT_1, Core.MEMORY_STALL, Core.LOCK_STALL],
            coremem_events=[Memory.DMA_S2MM_0_FINISHED_TASK, Memory.DMA_S2MM_0_FINISHED_BD,
                            Memory.DMA_S2MM_0_STREAM_STARVATION, Memory.DMA_S2MM_0_MEMORY_BACKPRESSURE],
            memtile_events=[MemTile.DMA_S2MM_SEL0_FINISHED_BD, MemTile.DMA_MM2S_SEL0_FINISHED_BD,
                            MemTile.DMA_MM2S_SEL0_STREAM_BACKPRESSURE, MemTile.DMA_MM2S_SEL0_MEMORY_STARVATION],
            shimtile_events=[Shim.DMA_MM2S_0_FINISHED_TASK, Shim.DMA_S2MM_0_FINISHED_TASK,
                             Shim.DMA_MM2S_0_STREAM_BACKPRESSURE, Shim.DMA_S2MM_0_STREAM_STARVATION],
            egress_shim_col=7,
        )
    return config, runtime


if __name__ == "__main__":
    pack_weights()
