"""Native MLFF16x pointwise, half-pixel resize and depthwise branches."""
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
import mlff8_front
from mlff8_tail import MLFF16_FRAME
from panel_dma import fill_panels, receive_panel, upload_panels
from strip_dma import make_strip_ingress

H, W, BLOCK, PATCHES = 16, 28, 4, 7
HIGH, LOW = (18, 30, 512), (10, 16, 128)
LOW_OFFSET = prod(HIGH)
SOURCE_SIZE = LOW_OFFSET + prod(LOW)
WEIGHT_FILE = HERE / "mlff16-front-weights.npz"
POINTWISE_STREAM_GUARD_WORDS = 64
BRANCHES = ("high", "low", "dpp")


def coefficients():
    model = onnx.load(HERE.parent / "mean-only.onnx")
    init = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    nodes = {n.name: n for n in model.graph.node}
    pw, dw = {}, {}
    for i, (name, channels) in enumerate(zip(BRANCHES, (512, 128, 256))):
        node = nodes[f"/mlff16x/pwconvs.{i}/_conv/Conv"]
        weights, bias = [init[k] for k in node.input[1:]]
        if weights.shape != (128, channels, 1, 1) or bias.shape != (128,):
            raise ValueError(f"Unexpected coefficients for {node.name}")
        panels = weights.reshape(16, 8, channels // 8, 8).transpose(0, 2, 1, 3).reshape(16, -1)
        vector_bias = np.tile(bias.reshape(16, 8), (1, 8))
        pw[name] = np.concatenate((vector_bias, panels), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16)
        node = nodes[f"/mlff16x/dwconvs.{i}/_conv/Conv"]
        weights, bias = [init[k] for k in node.input[1:]]
        if weights.shape != (128, 1, 3, 3) or bias.shape != (128,):
            raise ValueError(f"Unexpected coefficients for {node.name}")
        partitions = (slice(0, 64), slice(64, 128)) if i == 0 else (slice(None),)
        resize = mlff8_front.resize_coefficients(2**i) if i else []
        dw[name] = [np.concatenate((weights.reshape(128, 9).T[:, part].ravel(), bias[part], resize))
                    .astype(ml_dtypes.bfloat16).view(np.uint16) for part in partitions]
    return pw, dw


def pack_pointwise(pw, parts, panels, object_file):
    set_current_device(from_name("npu2", n_cols=1))
    n_in, n_out = panel_sizes(panels)
    run = pack.specialize(source=tensor(n_in), destination=tensor(n_out),
                          panels=panels, object_file=object_file)
    target = iron.zeros(n_out, dtype=np.uint16, device="npu")
    values = {}
    for name, matrices in pw.items():
        used = (matrices.shape[1] - 64) // 64 * 36
        stride = (64 + used + 63) // 64 * 64
        groups = []
        for m in matrices:
            bias = m[:64]
            payload = []
            for base in range(64, len(m), panels * 64):
                chunk = m[base:base + panels * 64]
                words = np.pad(np.concatenate((bias, bias, chunk)), (0, n_in - 128 - len(chunk)))
                run(iron.tensor(words, device="npu"), target)
                target.to("cpu")
                out = target.numpy()
                np.testing.assert_array_equal(out[:128], words[:128])
                payload.append(out[128:128 + len(chunk) // 64 * 36].copy())
            data = np.concatenate(payload)
            if not data.any():
                raise ValueError(f"Empty packed matrix for {name}")
            groups.append(np.pad(np.concatenate((bias, data)), (0, stride - 64 - used)))
        guard = np.zeros(POINTWISE_STREAM_GUARD_WORDS, dtype=np.uint16)
        count = parts[name]
        partitions = np.split(np.asarray(groups), count)
        for part, rows in enumerate(partitions):
            key = f"{name}{part}" if count > 1 else name
            values[key] = np.concatenate((rows.ravel(), guard))
    return values


def pack_weights():
    pw, _ = coefficients()
    values = pack_pointwise(pw, {"high": 2, "low": 1, "dpp": 1}, 64, "mlff8_front_pack.o")
    np.savez(WEIGHT_FILE, **values, source_sha256=packed_source_digest([p.ravel() for p in pw.values()]))


def convolve(window, ready, room, out, pw, dw, compute, first, end, step, scratch, weight_ready):
    if weight_ready is not None:
        weight_ready.acquire()
    ty = IntegerType.get_signless(32)
    for y in range_(first, end, step):
        for x in range_(0, W, BLOCK):
            ready.acquire()
            dst = out.acquire(1)
            coords = (arith.index_cast(ty, y), arith.index_cast(ty, x))
            if scratch is None:
                compute(window, dst, pw, dw, *coords)
            else:
                compute(window, dst, pw, dw, *coords, scratch)
            room.release()
            out.release(1)


def project_dpp(feed, cache, weights, compute, ready, complete):
    src = feed.acquire(1)
    compute(src, cache, weights)
    feed.release(1)
    ready.release()
    complete.acquire()


def convolve_dpp(cache, ready, room, out, dw, compute, first, end, step):
    ty = IntegerType.get_signless(32)
    ready.acquire()
    for y in range_(first, end, step):
        for x in range_(0, W, BLOCK):
            dst = out.acquire(1)
            compute(cache, dst, dw, arith.index_cast(ty, y), arith.index_cast(ty, x))
            out.release(1)
    room.release()


def load_pointwise(pw):
    with np.load(WEIGHT_FILE, allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest([p.ravel() for p in pw.values()]):
            raise ValueError("Stale MLFF16x pointwise weights")
        return {name: archive[name] for name in ("high0", "high1", "low", "dpp")}


def front_weight_payload():
    packed = load_pointwise(coefficients()[0])
    return np.concatenate([packed[part] for part in ("high0", "high1", "low")])


def make_configuration(source, source8, destination, *, share_high=False, pair_high=False, share_dpp=False,
                       trace_size=0, trace_dma=False, weight_source=None, weight_offset=0, weight_volume=0):
    pw, dw = coefficients()
    packed = load_pointwise(pw)

    workers, routes, dmas, ingress, egress, layout = [], [], [], [], [], []
    uploads, regions, deliveries = [], [], {}
    peer_slots = []
    high_object = "mlff16_high_pair" if pair_high else "mlff16_high"
    if trace_size:
        high_object += "_trace"
    high_object += ".o"
    branch_tiles = [[Tile(col, 2 + lane + int(col >= 6)) for lane in range(4 if col < 6 else 2)]
                    for col in range(8)]
    dpp_peers = branch_tiles[7]
    for col in range(8):
        high, is_dpp = col < 4, col >= 6
        name = "high" if high else "dpp" if is_dpp else "low"
        part = col % 2 if high else 0
        key = f"high{part}" if high else name
        weights = packed[key]
        depth = dw[name][part]
        channels = 64 if high else 128
        rows, lanes = (1, 4) if high else (2, 2 if is_dpp else 4)
        y_first = (col // 2 if high else col % 2) * (H // 2)
        step = rows * lanes
        patch_size = rows * BLOCK * channels
        obj = str(HERE / (high_object if high else "mlff16_front.o"))
        shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
        mem = Tile(col, 1)
        tiles = branch_tiles[col]
        if weight_source is not None and not is_dpp and key not in deliveries:
            peer = col + (2 if high else 1)
            upload, (deliveries[key],), panel_channels = upload_panels(
                shim, mem, [tiles + branch_tiles[peer]], weights.size, f"mlff16_front_weights_{key}",
                first_delivery=4,
            )
            routes.extend((upload, deliveries[key]))
            dmas.append(TileDma(mem, panel_channels))
            uploads.append(upload)
            regions.append((weight_offset, weights.size))
            weight_offset += weights.size
        result = ObjectFifo(tensor(lanes * patch_size), depth=2, name=f"mlff16_out_{col}")
        outs = result.prod().join([lane * patch_size for lane in range(lanes)], tile=mem,
                                  obj_types=[tensor(patch_size)] * lanes, depths=[1] * lanes)
        egress.append(result.cons(tile=shim))

        read_port = None
        if col == 0:
            trace_mem, trace_shim = mem, shim
        if is_dpp:
            raw_size, cache_size = prod(mlff8_front.DPP), 4 * 7 * channels
            if not share_dpp or col == 6:
                leader = Tile(col, 2)
                feed = ObjectFifo(tensor(raw_size), depth=1, name=f"mlff16_dpp_in_{col}")
                read_port = len(ingress)
                ingress.append(feed.prod(tile=shim))
                tmp = Buffer(tensor(cache_size), tile=leader, name=f"mlff16_dpp_leader_{col}")
                pwbuf = Buffer(initial_value=weights, tile=leader, name=f"mlff16_dpp_pw_{col}")
                warm = Kernel("ppmatting_mlff16_dpp_pw", obj, [tensor(raw_size), tensor(cache_size), tensor(len(weights))])
                followers = tiles + dpp_peers if share_dpp else tiles
                route = Flow(leader, followers, src_channel=1, dst_channel=0)
                routes.append(route)
                ready, complete = Lock(leader), Lock(leader)
                dmas.append(TileDma(leader, [DmaChannel(DMAChannelDir.MM2S, route.endpoint(leader), [
                    Bd(tmp, acquires=[Acquire(ready)], releases=[Release(complete)])
                ])]))
                workers.append(Worker(project_dpp, [feed.cons(), tmp, pwbuf, warm, ready, complete],
                                      tile=leader, stack_size=2560, name=f"mlff16_dpp_project_{col}"))
            compute = Kernel("ppmatting_mlff16_dpp_resize", obj,
                             [tensor(cache_size), tensor(patch_size), tensor(len(depth)), np.int32, np.int32])
            layout.append((y_first, step, channels, 256, None))
        else:
            frame = HIGH if high else LOW
            scale = 1 if high else 2
            stride = frame[1] * frame[2]
            pixels = BLOCK // scale + 2
            window_y = 3
            window_x = pixels * frame[2]
            span = stride * (window_y + (lanes - 1) * rows // scale)
            if high and share_high and part:
                slots = peer_slots
            else:
                peers = branch_tiles[col + 1] if high and share_high else []
                port, paths, programs, slots = make_strip_ingress(
                    shim, mem, tiles, name=f"mlff16_in_{col}", stride=stride,
                    window_height=window_y, window_width=window_x, y_step=rows // scale,
                    x_step=BLOCK // scale * frame[2], windows=PATCHES,
                    pixel_width=frame[2] if window_x // 2 > 1023 else None, peers=peers,
                )
                read_port = len(ingress)
                ingress.append(port)
                routes.extend(paths)
                dmas.extend(programs)
                if peers:
                    slots, peer_slots = slots[:lanes], slots[lanes:]
            layout.append((y_first, step, channels, part * 64 if high else 128,
                           (0 if high else LOW_OFFSET, stride, scale, span)))
            signature = [tensor(window_y * window_x), tensor(patch_size), tensor(len(weights)),
                         tensor(len(depth)), np.int32, np.int32]
            scratch_size = window_y * pixels * channels
            if high:
                signature.append(tensor(scratch_size))
            compute = Kernel("ppmatting_mlff16_high_cached" if high else "ppmatting_mlff16_low", obj, signature)

        for lane, tile in enumerate(tiles):
            first = y_first + lane * rows
            end = first + H // 2
            dbuf = Buffer(initial_value=depth, tile=tile, name=f"mlff16_dw_{col}_{lane}")
            out = outs[lane].prod()
            if is_dpp:
                cache = Buffer(tensor(cache_size), tile=tile, name=f"mlff16_dpp_cache_{col}_{lane}")
                room, ready = Lock(tile, init=1), Lock(tile)
                dmas.append(TileDma(tile, [DmaChannel(DMAChannelDir.S2MM, route.endpoint(tile), [
                    Bd(cache, acquires=[Acquire(room)], releases=[Release(ready)])
                ])]))
                fn = convolve_dpp
                args = [cache, ready, room, out, dbuf, compute, first, end, step]
                stack = 8704
            else:
                wbuf, weight_ready, weight_channels = receive_panel(
                    tile, deliveries.get(key), weights, f"mlff16_pw_{col}_{lane}",
                )
                if weight_channels:
                    dmas.append(TileDma(tile, weight_channels))
                scratch = Buffer(tensor(scratch_size), tile=tile, name=f"mlff16_pw_cache_{col}_{lane}") if high else None
                fn = convolve
                args = [*slots[lane], out, wbuf, dbuf, compute, first, end, step, scratch, weight_ready]
                stack = 2048 if high else 12288
            workers.append(Worker(fn, args, tile=tile, stack_size=stack, name=f"mlff16_front_{col}_{lane}"))

        layout[-1] += (read_port,)

    def transfer(src, src8, dst, weight_buffer, ports):
        group = TaskGroup()
        fill_panels(ports[len(ingress) + len(egress):], regions, weight_buffer, weight_volume, group)
        pitch = MLFF16_FRAME[1] * MLFF16_FRAME[2]
        pixel = MLFF16_FRAME[2]
        volume = prod(MLFF16_FRAME)
        for col, (first, step, channels, base, input_layout, read_port) in enumerate(layout):
            if input_layout is None and read_port is not None:
                tap = TensorAccessPattern((1, mlff8_front.SOURCE_SIZE), mlff8_front.OFFSETS[2],
                                          [1, 1, 1, prod(mlff8_front.DPP)], [0, 0, 0, 1])
                ports[read_port].fill(src8, tap=tap, group=group)
            for y in range(first, first + H // 2, step):
                tap = TensorAccessPattern((1, volume), (y + 3) * pitch + 3 * pixel + base,
                                          [PATCHES, step, BLOCK, channels], [BLOCK * pixel, pitch, pixel, 1])
                ports[len(ingress) + col].drain(dst, tap=tap, group=group, wait=True)
                if input_layout is not None and read_port is not None:
                    offset, stride, scale, span = input_layout
                    tap = TensorAccessPattern((1, SOURCE_SIZE), offset + y // scale * stride,
                                              [1, 1, 1, span], [0, 0, 0, 1])
                    ports[read_port].fill(src, tap=tap, group=group)
        group.finish()

    def sequence(src, src8, dst, *ports):
        transfer(src, src8, dst, None, ports)

    def sequence_dma(src, src8, dst, weight_buffer, *ports):
        transfer(src, src8, dst, weight_buffer, ports)

    entries = [source, source8, destination]
    if weight_source is not None:
        entries.append(weight_source)
    runtime = Runtime(sequence if weight_source is None else sequence_dma, [*entries, *ingress, *egress, *uploads],
                      name="mlff16_front", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    config = DeviceConfiguration("mlff16_front_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime])
    if trace_size:
        from types import SimpleNamespace
        from aie.utils.trace.events import CoreEventAIE2P as Core, MemEventAIE2P as Memory
        from aie.utils.trace.events import MemTileEventAIE2P as MemTile, ShimTileEventAIE2P as Shim

        config.enable_trace(
            trace_size=trace_size,
            workers=[workers[1], *([SimpleNamespace(tile=trace_mem), SimpleNamespace(tile=trace_shim)] if trace_dma else [])],
            coretile_events=[Core.INSTR_EVENT_0, Core.INSTR_EVENT_1, Core.MEMORY_STALL, Core.LOCK_STALL],
            coremem_events=[Memory.DMA_S2MM_0_FINISHED_TASK, Memory.DMA_S2MM_0_FINISHED_BD,
                            Memory.DMA_S2MM_0_STREAM_STARVATION, Memory.DMA_S2MM_0_MEMORY_BACKPRESSURE] if trace_dma else None,
            memtile_events=[MemTile.DMA_S2MM_SEL0_FINISHED_BD, MemTile.DMA_MM2S_SEL0_FINISHED_BD,
                            MemTile.DMA_MM2S_SEL0_STREAM_BACKPRESSURE, MemTile.DMA_MM2S_SEL0_MEMORY_STARVATION],
            shimtile_events=[Shim.DMA_MM2S_0_FINISHED_TASK, Shim.DMA_S2MM_0_FINISHED_TASK,
                             Shim.DMA_MM2S_0_STREAM_BACKPRESSURE, Shim.DMA_S2MM_0_STREAM_STARVATION],
            egress_shim_col=7,
        )
    return config, runtime


if __name__ == "__main__":
    pack_weights()
