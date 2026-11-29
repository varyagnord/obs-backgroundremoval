"""All eight heads and the output projection of each DPP attention scale."""
from itertools import accumulate
from math import prod

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow, Kernel,
                      Lock, ObjectFifo, PacketDest, PacketFlow, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
import dpp_mlp
from dpp_tail import CHANNELS, GRIDS, LANES, PIXELS, SLICE
from mlff16_front import pack_pointwise
from panel_dma import fill_panels, receive_panel, upload_panels

WEIGHT_FILE = HERE / "dpp-attention-weights.npz"
POOLED_START = dpp_mlp.SOURCE_SIZE
POOLED = tuple(accumulate((POOLED_START, *(g * g * CHANNELS for g in GRIDS[:-1]))))
SOURCE_SIZE = POOLED_START + sum(g * g * CHANNELS for g in GRIDS)


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    nodes = {node.name: node for node in graph.node}

    def pointwise(name, count):
        node = nodes[name]
        weight, bias = [values[item] for item in node.input[1:]]
        if weight.shape != (count, CHANNELS, 1, 1) or bias.shape != (count,):
            raise ValueError(f"Unexpected weights for {node.name}")
        panels = weight.reshape(count // 8, 8, CHANNELS // 8, 8).transpose(0, 2, 1, 3).reshape(count // 8, -1)
        bias = np.tile(bias.reshape(-1, 8), (1, 8))
        return np.concatenate((bias, panels), axis=1).astype(ml_dtypes.bfloat16).view(np.uint16)

    packed = {}
    for i, grid in enumerate(reversed(GRIDS)):
        root = f"/dpp/pp2.{i}/pp2.{i}.1/transformer_blocks.0/attn"
        query, key, value = (pointwise(f"{root}/to_{kind}/c/Conv", width)
                             for kind, width in (("q", 128), ("k", 128), ("v", 256)))
        packed[f"heads{grid}_"] = np.concatenate((query.reshape(8, 2, -1), key.reshape(8, 2, -1),
                                                  value.reshape(8, 4, -1)), axis=1).reshape(64, -1)
        packed[f"projection{grid}_"] = pointwise(f"{root}/proj/proj.1/c/Conv", CHANNELS)
    return packed


def pack_weights():
    matrices = coefficients()
    parts = {name: 8 if name.startswith("heads") else 4 for name in matrices}
    payload = pack_pointwise(matrices, parts, 64, "mlff8_front_pack.o")
    np.savez(WEIGHT_FILE, **payload, source_sha256=packed_source_digest([p.ravel() for p in matrices.values()]))


def load_weights():
    with np.load(WEIGHT_FILE, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([p.ravel() for p in coefficients().values()]):
            raise ValueError("Stale DPP attention weights")
        return {key: f[key] for key in f.files if key != "source_sha256"}


def receive(tile, data, stream, *, taps=(), prefix=()):
    room, loaded = Lock(tile, init=1), Lock(tile)
    if not taps:
        bds = [Bd(data, acquires=[Acquire(room)], releases=[Release(loaded)])]
    elif len(taps) == 2:
        neutral = Lock(tile)
        bds = [Bd(data, tap=taps[0], acquires=[Acquire(room)], releases=[Release(neutral, 0)]),
               Bd(data, tap=taps[1], acquires=[Acquire(neutral, 0, greater_equal=False)], releases=[Release(loaded)])]
    else:
        raise ValueError("Attention receive supports one or two transfers")
    return room, loaded, DmaChannel(DMAChannelDir.S2MM, stream.endpoint(tile), [*prefix, *bds])


def head_weight_payload(*, include_projection=False):
    weights = load_weights()
    heads = [weights[f"heads{grid}_{head}"] for grid in GRIDS for head in range(8)]
    if include_projection:
        heads.extend(weights[f"projection{grid}_{lane}"] for grid in GRIDS for lane in range(LANES))
    return np.concatenate(heads)


def produce_heads(source, ready, room, target, target_free, target_done, params, vectors, kernel, weights_ready):
    ready.acquire()
    target_free.acquire()
    if weights_ready is not None:
        weights_ready.acquire()
    kernel(source, target, params, vectors)
    room.release()
    target_done.release()


def project_rows(activations, ready, room, source, source_ready, source_room, out, params, kernel, grid, part):
    ty = IntegerType.get_signless(32)
    ready.acquire()
    source_ready.acquire()
    for y in range_(grid):
        target = out.acquire(1)
        kernel(activations, source, target, params, arith.index_cast(ty, y), part)
        out.release(1)
    room.release()
    source_room.release()


def produce_pooled_heads(raw, raw_ready, raw_room, source, send_ready, sent, indices, coeff, starts,
                         pool_kernel, tokens, target, target_free, target_done, params, vectors, head_kernel, weights_ready):
    raw_ready.acquire()
    pool_kernel(raw, source, indices, coeff, starts, tokens, -1)
    raw_room.release()
    send_ready.release()
    target_free.acquire()
    if weights_ready is not None:
        weights_ready.acquire()
    head_kernel(source, target, params, vectors)
    target_done.release()
    sent.acquire()


def make_configuration(data, *, matrix=False, fuse_pool=False, trace_size=0, vector_softmax=False,
                       weight_offset=None, weight_volume=0, projection_weight_dma=False):
    weights = load_weights()
    merge_offset = None
    if projection_weight_dma:
        if weight_offset is None:
            raise ValueError("DPP projection weight DMA requires head weight DMA")
        merge_offset = weight_offset + sum(weights[f"heads{g}_{h}"].size for g in GRIDS for h in range(8))
    workers, routes, dmas, ingress, egress = [], [], [], [], []
    uploads, regions = [], []
    if fuse_pool:
        tables = pool_coefficients()
        mid_shim = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
        leaders = [Tile(col, 2) for col in (0, 3, 6)]
        raw_feed = Flow(mid_shim, leaders, src_channel=0, dst_channel=0, shim_symbol="dpp_fused_pool_mid")
        ingress.append(raw_feed)
        routes.append(raw_feed)
    grid_layout = tuple(zip(GRIDS, (0, 3, 6)))
    if trace_size:
        grid_layout = grid_layout[:1]
    for i, (grid, base) in enumerate(grid_layout):
        packed_heads = 2 if grid == 2 else 1
        columns = 2 // packed_heads
        tokens = grid * grid
        per_head = packed_heads * 32
        half = CHANNELS // columns
        words = tokens * CHANNELS // 2
        row_out = grid * SLICE
        shims = [Tile(base, 0, tile_type=AIETileType.ShimNOCTile),
                 Tile(base + columns, 0, tile_type=AIETileType.ShimNOCTile)]
        collect = [Tile(base + j, 1) for j in range(columns)]
        bridge = collect[-1]
        project_memory = Tile(base + columns, 1)
        head_tiles = [[Tile(base + c, tile) for tile in range(2, 6)] for c in range(columns)]
        projection_tiles = [Tile(base + columns, tile) for tile in range(2, 6)]
        if merge_offset is None:
            send = Flow(bridge, projection_tiles, src_channel=0, dst_channel=1)
        else:
            send = PacketFlow(0, bridge, projection_tiles[0], src_channel=0, dst_channel=1,
                              extra_dsts=[PacketDest(tile, channel=1) for tile in projection_tiles[1:]])
        if fuse_pool:
            leader = leaders[i]
            head_tiles[0][0] = leader
            feed = Flow(leader, [*sum(head_tiles, [])[1:], *projection_tiles], src_channel=1, dst_channel=0)
        else:
            feed = Flow(shims[0], [*sum(head_tiles, []), *projection_tiles], src_channel=0, dst_channel=0,
                        shim_symbol=f"dpp_attention_input_{grid}")
            ingress.append(feed)
        routes.extend((feed, send))
        out = ObjectFifo(tensor(row_out * LANES), depth=2, name=f"dpp_attention_out_{grid}")
        computed = out.prod().join([j * row_out for j in range(LANES)], tile=project_memory,
                                   obj_types=[tensor(row_out)] * LANES, depths=[1] * LANES)
        egress.append(out.cons(tile=shims[1]))
        suffix = "_softmax" if vector_softmax else ""
        if trace_size and grid == 6:
            suffix += "_trace"
        obj = str(HERE / f"dpp_attention_{grid}_{'matrix' if matrix else 'dot'}{suffix}.o")
        head_params = [weights[f"heads{grid}_{j}"] for j in range(8)]
        merge_weights = [weights[f"projection{grid}_{j}"] for j in range(4)]
        head_kernel = Kernel(f"ppmatting_dpp_heads_{grid}", obj,
                             [tensor(tokens * CHANNELS), tensor(tokens * per_head),
                              tensor(len(head_params[0]) * packed_heads), tensor(tokens * SLICE)])
        attention_type = np.ndarray[(words,), np.dtype[np.uint32]]
        project = Kernel(f"ppmatting_dpp_attn_project_{grid}", obj,
                         [attention_type, tensor(tokens * CHANNELS), tensor(row_out),
                          tensor(len(merge_weights[0])), np.int32, np.int32])
        half_transfers, collection = [], []
        for j, mem in enumerate(collect):
            size = tokens * half // 2
            slab = Buffer(np.ndarray[(size,), np.dtype[np.uint32]], tile=mem, name=f"dpp_head_slab_{grid}_{j}")
            empty, full = Lock(mem, init=LANES), Lock(mem)
            # The eastern memory tile DMA reads both of the adjacent head slabs.
            half_transfers.append(Bd(slab, acquires=[Acquire(full, LANES)], releases=[Release(empty, LANES)],
                                     packet=(0, 0) if merge_offset is not None else None))
            receives = []
            deliveries = [None] * LANES
            if weight_offset is not None:
                weight_shim = shims[0] if j == 0 else Tile(base + j, 0, tile_type=AIETileType.ShimNOCTile)
                panel_words = packed_heads * head_params[0].size
                upload, deliveries, channels = upload_panels(
                    weight_shim, mem, head_tiles[j], panel_words, f"dpp_head_weights_{grid}_{j}",
                )
                routes.extend((upload, *deliveries))
                receives.extend(channels)
                uploads.append(upload)
                regions.append((weight_offset, LANES * panel_words))
                weight_offset += LANES * panel_words
            for k, tile in enumerate(head_tiles[j]):
                part = j * LANES + k
                link = Flow(tile, mem, src_channel=0, dst_channel=k)
                routes.append(link)
                tap = TensorAccessPattern((1, size), k * per_head // 2, [1, 1, tokens, per_head // 2],
                                          [0, 0, half // 2, 1])
                receives.append(DmaChannel(DMAChannelDir.S2MM, link.endpoint(mem), [
                    Bd(slab, tap=tap, acquires=[Acquire(empty)], releases=[Release(full)])
                ]))
                source = Buffer(tensor(tokens * CHANNELS), tile=tile, name=f"dpp_head_input_{grid}_{part}")
                result = Buffer(tensor(tokens * per_head), tile=tile, name=f"dpp_head_value_{grid}_{part}")
                available, ready = Lock(tile, init=1), Lock(tile)
                emit = DmaChannel(DMAChannelDir.MM2S, link.endpoint(tile), [
                    Bd(result, acquires=[Acquire(ready)], releases=[Release(available)])
                ])
                selected = np.concatenate(head_params[packed_heads * part:packed_heads * (part + 1)])
                params, weights_ready, weight_dma = receive_panel(
                    tile, deliveries[k], selected, f"dpp_head_weights_{grid}_{part}",
                )
                qkv = Buffer(tensor(tokens * SLICE), tile=tile, name=f"dpp_qkv_{grid}_{part}")
                if fuse_pool and part == 0:
                    values = tables[grid]
                    mid = Buffer(tensor(PIXELS * CHANNELS), tile=tile, name=f"dpp_mid_input_{grid}")
                    mid_room, mid_ready, mid_read = receive(tile, mid, raw_feed)
                    emit_ready, sent = Lock(tile), Lock(tile)
                    emit_pool = DmaChannel(DMAChannelDir.MM2S, feed.endpoint(tile), [
                        Bd(source, acquires=[Acquire(emit_ready)], releases=[Release(sent)])
                    ])
                    coefficients = [Buffer(initial_value=arr, tile=tile, name=f"dpp_pool_const_{grid}_{x}")
                                    for x, arr in enumerate(values)]
                    pool_kernel = Kernel(f"ppmatting_dpp_pool_{grid}", str(HERE / "dpp_pool.o"),
                                         [tensor(PIXELS * CHANNELS), tensor(tokens * CHANNELS),
                                          *(tensor(len(arr)) for arr in values), np.int32, np.int32])
                    args = [mid, mid_ready, mid_room, source, emit_ready, sent, *coefficients, pool_kernel, tokens,
                            result, available, ready, params, qkv, head_kernel, weights_ready]
                    dmas.append(TileDma(tile, [mid_read, emit_pool, emit, *weight_dma]))
                    fn, stack = produce_pooled_heads, 5440 if vector_softmax and matrix else 4096 if vector_softmax else 3328 if matrix else 3072
                else:
                    room, loaded, read = receive(tile, source, feed)
                    dmas.append(TileDma(tile, [read, emit, *weight_dma]))
                    args = [source, loaded, room, result, available, ready, params, qkv, head_kernel, weights_ready]
                    fn, stack = produce_heads, 5440 if vector_softmax and matrix else 4096
                workers.append(Worker(fn, args, tile=tile, stack_size=stack, name=f"dpp_head_{grid}_{part}"))

            collection.append(receives)
        if merge_offset is not None:
            words_per_panel = merge_weights[0].size // 2
            bank_words = words_per_panel * LANES
            bank = Buffer(np.ndarray[(bank_words,), np.dtype[np.uint32]], tile=bridge,
                          name=f"dpp_projection_weight_bank_{grid}")
            neutral, weights_arrived = Lock(bridge), Lock(bridge)
            ingress_weights = Flow(shims[1], bridge, src_channel=0, dst_channel=4,
                                   shim_symbol=f"dpp_projection_weights_{grid}_upload")
            routes.append(ingress_weights)
            collection[-1].append(DmaChannel(DMAChannelDir.S2MM, ingress_weights.endpoint(bridge), [
                Bd(bank, acquires=[Acquire(neutral, 0, greater_equal=False)],
                   releases=[Release(weights_arrived)])
            ]))
            uploads.append(ingress_weights)
            regions.append((merge_offset, bank_words * 2))
            merge_offset += bank_words * 2
            # The same MM2S channel sends every weight panel before broadcasting the head output.
            preludes = []
            for lane, tile in enumerate(projection_tiles):
                route = PacketFlow(1 + lane, bridge, tile, src_channel=0, dst_channel=1)
                routes.append(route)
                tap = TensorAccessPattern((1, bank_words), lane * words_per_panel,
                                          [1, 1, 1, words_per_panel], [0, 0, 0, 1])
                acquisition = Acquire(weights_arrived) if lane == 0 else Acquire(neutral, 0, greater_equal=False)
                preludes.append(Bd(bank, tap=tap, acquires=[acquisition],
                                   releases=[Release(neutral, 0)], packet=(0, 1 + lane)))
            half_transfers = preludes + half_transfers
        collection[-1].append(DmaChannel(DMAChannelDir.MM2S, send.endpoint(bridge), half_transfers))
        dmas.extend(TileDma(mem, bds) for mem, bds in zip(collect, collection))

        taps = tuple(TensorAccessPattern((1, words), j * half // 2, [1, 1, tokens, half // 2],
                                        [0, 0, CHANNELS // 2, 1]) for j in range(columns)) if columns == 2 else ()
        for lane, tile in enumerate(projection_tiles):
            raw = Buffer(tensor(tokens * CHANNELS), tile=tile, name=f"dpp_attn_skip_{grid}_{lane}")
            values = Buffer(attention_type, tile=tile, name=f"dpp_attn_values_{grid}_{lane}")
            room_raw, ready_raw, read = receive(tile, raw, feed)
            tag = f"dpp_attn_projection_{grid}_{lane}"
            prefix = []
            if merge_offset is None:
                params = Buffer(initial_value=merge_weights[lane], tile=tile, name=tag)
            else:
                params = Buffer(tensor(merge_weights[lane].size), tile=tile, name=tag)
                neutral = Lock(tile)
                # The two streams arrive in descriptor order, so head readiness covers the weights.
                prefix.append(Bd(params, acquires=[Acquire(neutral, 0, greater_equal=False)],
                                 releases=[Release(neutral, 0)]))
            room_val, ready_val, heads = receive(tile, values, send, taps=taps, prefix=prefix)
            args = [values, ready_val, room_val, raw, ready_raw, room_raw, computed[lane].prod(),
                    params, project, grid, lane]
            workers.append(Worker(project_rows, args, tile=tile, stack_size=1536, name=f"dpp_attn_out_{grid}_{lane}"))
            dmas.append(TileDma(tile, [read, heads]))

    def sequence(buffer, *ports):
        tasks = TaskGroup()
        fill_panels(ports[len(ingress) + len(egress):], regions, buffer, weight_volume, tasks)
        for i, (grid, _) in enumerate(grid_layout):
            out = TensorAccessPattern((1, SOURCE_SIZE), dpp_mlp.BRANCH_RESIDUAL[i], [grid, LANES, grid, SLICE],
                                      [grid * CHANNELS, SLICE, CHANNELS, 1])
            src = TensorAccessPattern((1, SOURCE_SIZE), POOLED[i], [1, 1, 1, grid * grid * CHANNELS], [0, 0, 0, 1])
            ports[len(ingress) + i].drain(buffer, tap=out, group=tasks, wait=True)
            if not fuse_pool:
                ports[i].fill(buffer, tap=src, group=tasks)
        if fuse_pool:
            tap = TensorAccessPattern((1, SOURCE_SIZE), 0, [1, 1, 1, PIXELS * CHANNELS], [0, 0, 0, 1])
            ports[0].fill(buffer, tap=tap, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [data, *ingress, *egress, *uploads], name="dpp_attention", implicit_configure=False)
    for path in routes:
        runtime.add_flow(path)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    config = DeviceConfiguration("dpp_attention_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime])
    if trace_size:
        from aie.utils.trace.events import CoreEventAIE2P as Core
        config.enable_trace(trace_size=trace_size, workers=[workers[0]],
                            coretile_events=[Core.INSTR_EVENT_0, Core.INSTR_EVENT_1, Core.MEMORY_STALL, Core.LOCK_STALL],
                            egress_shim_col=7)
    return config, runtime


def pool_coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in graph.node
              if n.op_type == "Constant" and n.attribute and n.attribute[0].type == onnx.AttributeProto.TENSOR}
    tables = {}
    for i, grid in enumerate(reversed(GRIDS)):
        prefix = f"/dpp/pp2.{i}/pp2.{i}.0"
        vertical = values[f"{prefix}/Div_2_output_0"]
        horizontal = values[f"{prefix}/Transpose_output_0"]
        if vertical.shape != (grid, 4) or horizontal.shape != (7, grid):
            raise ValueError("Unexpected adaptive pooling matrices")
        indices, weights, starts = [], [], [0]
        for y in range(grid):
            for x in range(grid):
                for ky, wy in enumerate(vertical[y]):
                    for kx, wx in enumerate(horizontal[:, x]):
                        if wy != 0 and wx != 0:
                            indices.append(ky * 7 + kx)
                            weights.append(wy * wx)
                starts.append(len(indices))
        tables[grid] = (np.asarray(indices, np.uint16), np.asarray(weights, ml_dtypes.bfloat16).view(np.uint16),
                        np.asarray(starts, np.uint16))
    return tables


def pool_tiles(source, ready, room, out, idx, mix, bounds, kernel, tokens, part):
    ready.acquire()
    result = out.acquire(1)
    kernel(source, result, idx, mix, bounds, tokens, part)
    room.release()
    out.release(1)


def make_pool_configuration(data):
    tables = pool_coefficients()
    index_count = max(len(values[0]) for values in tables.values())
    bounds_count = max(len(values[2]) for values in tables.values())
    workers, routes, programs, out_ports = [], [], [], []
    shims = [Tile(c, 0, tile_type=AIETileType.ShimNOCTile) for c in range(3)]
    tiles = [[Tile(c, j) for j in range(2, 6)] for c in range(3)]
    raw_size = PIXELS * CHANNELS
    feed = Flow(shims[0], sum(tiles, []), src_channel=0, dst_channel=0, shim_symbol="dpp_pool_input")
    routes.append(feed)
    for i, (grid, columns) in enumerate(zip(GRIDS, tiles)):
        tokens = grid * grid
        part = tokens * SLICE
        key = [tensor(raw_size), tensor(part), tensor(index_count), tensor(index_count), tensor(bounds_count),
               np.int32, np.int32]
        compute = Kernel(f"ppmatting_dpp_pool_{grid}", str(HERE / "dpp_pool.o"), key)
        out = ObjectFifo(tensor(part * LANES), depth=2, name=f"dpp_pool_out_{grid}")
        fork = out.prod().join([p * part for p in range(LANES)], tile=Tile(i, 1),
                              obj_types=[tensor(part)] * LANES, depths=[1] * LANES)
        out_ports.append(out.cons(tile=shims[i]))
        idx, mix, bounds = tables[grid]
        padded = [np.pad(array, (0, size - len(array))) for array, size in
                  zip((idx, mix, bounds), (index_count, index_count, bounds_count))]
        for lane, tile in enumerate(columns):
            source = Buffer(tensor(raw_size), tile=tile, name=f"dpp_pool_src_{grid}_{lane}")
            room, ready, read = receive(tile, source, feed)
            programs.append(TileDma(tile, [read]))
            weight = [Buffer(initial_value=arr, tile=tile, name=f"dpp_pool_{grid}_{lane}_{i}")
                      for i, arr in enumerate(padded)]
            workers.append(Worker(pool_tiles, [source, ready, room, fork[lane].prod(), *weight, compute, tokens, lane],
                                  tile=tile, stack_size=2048, name=f"dpp_pool_{grid}_{lane}"))

    def sequence(buffer, ingress, *egress):
        tasks = TaskGroup()
        for i, grid in enumerate(GRIDS):
            tap = TensorAccessPattern((1, SOURCE_SIZE), POOLED[i], [LANES, 1, grid * grid, SLICE],
                                      [SLICE, 0, CHANNELS, 1])
            egress[i].drain(buffer, tap=tap, group=tasks, wait=True)
        tap = TensorAccessPattern((1, SOURCE_SIZE), 0, [1, 1, 1, raw_size], [0, 0, 0, 1])
        ingress.fill(buffer, tap=tap, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [data, feed, *out_ports], name="dpp_pool", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    return DeviceConfiguration("dpp_pool_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


if __name__ == "__main__":
    pack_weights()
