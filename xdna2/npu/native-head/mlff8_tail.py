"""Fused multiscale attention and projection using circuit-switched tile DMA."""
import argparse
from math import prod

import aie.iron as iron
from aie.dialects import arith
from aie.ir import IntegerType
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, DeviceConfiguration, DmaChannel, Flow,
                      Kernel, Lock, Release, Runtime, TaskGroup, TileDma, Worker)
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
from mlff4_front import LOW, STEM_FEATURE_INPUT
from panel_dma import receive_panel, upload_panels
from projection import attention_parameters, packed_tail_attention_weights
from strip_dma import make_strip_ingress

H, W = LOW[0] - 2, LOW[1] - 2
BRANCH = 96
ACTIVE, C = BRANCH * 3, BRANCH * 3 + 8
BLOCK, LANES, PAIRS = 4, 4, 4
AT_ROWS, AT_WIDTH = 7, BLOCK + 6
PJ_ROWS, PJ_WIDTH = 3, BLOCK + 2
RAW_PATCH = AT_ROWS * AT_WIDTH * C
PROJECTION_PATCH = PJ_ROWS * PJ_WIDTH * C
FRAME = (H + 6, W + 6, C)
INPUT_SIZE = int(np.prod(FRAME))
WINDOWS = W // BLOCK
STRIPES = H // (LANES * PAIRS)
PART = BLOCK * 16
MATRIX_PANELS = 9 * ACTIVE // 8
CHUNK_PANELS = 72
MLFF16_FRAME = (16 + 6, 28 + 6, 384 + 8)
MLFF32_FRAME = (8 + 6, 14 + 6, 512 + 8)
MLFF32_ALIGNED_FRAME = (8 + 6, 14 + 6, 512 + 32)
FRAMES = {8: FRAME, 16: MLFF16_FRAME, 32: MLFF32_FRAME}


def weight_path(level):
    return HERE / f"mlff{level}-bfp-weights.npz"


def coefficients(level=8):
    active = FRAMES[level][2] - 8
    output = {8: 64, 16: 96, 32: 128}[level]
    groups = output // 8
    model = onnx.load(HERE.parent / "mean-only.onnx").graph
    initializers = {item.name: numpy_helper.to_array(item) for item in model.initializer}
    node = next(n for n in model.node if n.name == f"/mlff{level}x/conv_out/_conv/Conv")
    weights, bias = [initializers[k] for k in node.input[1:]]
    if weights.shape != (output, active, 3, 3) or bias.shape != (output,):
        raise ValueError("Unexpected projection dimensions")
    chunks = weights.reshape(groups, 8, active // 8, 8, 3, 3).transpose(0, 4, 5, 2, 1, 3).reshape(groups, -1)
    elements = np.concatenate((chunks, np.tile(bias.reshape(groups, 8), (1, 8))), axis=1)
    return elements.astype(ml_dtypes.bfloat16).view(np.uint16)


def pack_weights(level=8):
    set_current_device(from_name("npu2", n_cols=1))
    size_in, size_out = panel_sizes(CHUNK_PANELS)
    run = pack.specialize(source=tensor(size_in), destination=tensor(size_out),
                          panels=CHUNK_PANELS, object_file="mlff8_pack.o")
    coeff = coefficients(level)
    if 2 * ((len(coeff[0]) - 64) // 64) % CHUNK_PANELS:
        raise ValueError("BFP conversion chunks must cover the tap panels exactly")
    target = iron.zeros(size_out, dtype=np.uint16, device="npu")
    boards = []
    for first, second in zip(coeff[::2], coeff[1::2]):
        biases = np.concatenate((first[-64:], second[-64:]))
        chunk_values = CHUNK_PANELS // 2 * 64
        packed_values = CHUNK_PANELS // 2 * 36
        halves = [[first[-64:]], [second[-64:]]]
        for left, right in zip(first[:-64].reshape(-1, chunk_values), second[:-64].reshape(-1, chunk_values)):
            source = iron.tensor(np.concatenate((biases, left, right)), device="npu")
            run(source, target)
            target.to("cpu")
            packed = target.numpy()
            np.testing.assert_array_equal(packed[:128], biases)
            halves[0].append(packed[128:128 + packed_values].copy())
            halves[1].append(packed[128 + packed_values:128 + 2 * packed_values].copy())
        guard = np.zeros(128, dtype=np.uint16)
        if level == 8:
            boards.append(np.concatenate((*halves[0], guard, *halves[1], guard)))
        else:
            boards.extend(np.concatenate((*half, guard)) for half in halves)
    np.savez(weight_path(level), panels=boards, source_sha256=packed_source_digest(coeff))


def load_projection_weights(level):
    with np.load(weight_path(level), allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest(coefficients(level)):
            raise ValueError(f"MLFF{level} packed projection weights are stale")
        return archive["panels"]


def make_configuration(source, destination, *, attention=True, probe=False, variant="aligned",
                       level=8, output_shape=LOW, output_offset=0, output_buffer=STEM_FEATURE_INPUT,
                       weight_source=None, weight_offset=0, weight_volume=0, packed_attention=False):
    if packed_attention and (probe or (level, variant) not in ((8, "carry"), (16, "carry"), (32, "wide"))):
        raise ValueError("Unsupported packed attention configuration")
    if level not in FRAMES or (level != 8 and probe):
        raise ValueError("Unsupported attention configuration")
    if level != 8 and variant not in ("aligned", "carry") and (level, variant) != (32, "wide"):
        raise ValueError("Unsupported attention configuration")
    frame = MLFF32_ALIGNED_FRAME if variant == "wide" else FRAMES[level]
    height, width, channels = frame[0] - 6, frame[1] - 6, frame[2]
    cols_per_cluster = {8: 2, 16: 4, 32: 5}[level]
    block = 2 if level == 32 else BLOCK
    at_width, pj_width = block + 6, block + 2
    clusters, groups = 8 // cols_per_cluster, cols_per_cluster - 1
    out_part = 16 if level == 8 else 8
    out_group = out_part * LANES
    if (height, width, out_group * groups) != (output_shape[0] - 2, output_shape[1] - 2, output_shape[2]):
        raise ValueError("Projection output must have a one-pixel halo")
    words = out_part // 2
    part = block * out_part
    raw_patch = AT_ROWS * at_width * channels
    proj_patch = PJ_ROWS * pj_width * channels
    stripes, windows = height // (LANES * clusters), width // block
    resident_stripes = stripes if packed_attention else 1
    prefix = f"mlff{level}"
    weights = load_projection_weights(level)
    if weight_source is not None and weights.shape[0] != groups * LANES:
        raise ValueError("Each projection lane must have one packed weight panel")
    coeff = packed_tail_attention_weights(level) if packed_attention else attention_parameters(level)
    suffix = "probe" if probe else "tail"
    tag = "" if variant == "aligned" else f"_{variant}"
    packed = "_packed" if packed_attention else ""
    object_file = str(HERE / f"{prefix}_{suffix}{tag}{packed}.o")
    carry = variant in ("carry", "wide")
    carry_size = AT_ROWS * (at_width - block) * 8
    split = {8: 0, 16: 1, 32: 2}[level]
    raw_row = at_width * channels * split
    if split:
        signature = [tensor(raw_row), tensor(raw_patch - raw_row), tensor(len(coeff))]
    else:
        signature = [tensor(raw_patch), tensor(len(coeff))]
    if carry:
        signature.extend((tensor(carry_size), np.int32))
    gate_name = f"ppmatting_{prefix}_attention"
    if split:
        gate_name += "_split"
    if carry:
        gate_name += "_cached"
    gate = Kernel(gate_name, object_file, signature)
    project = Kernel(f"ppmatting_{prefix}_" + ("probe" if probe else "projection"), object_file,
                     [tensor(proj_patch), tensor(part), tensor(len(weights[0]))])
    workers, routes, programs, ingress, egress, uploads = [], [], [], [], [], []
    weight_routes = []

    def run_gate(data, ready, release_to_projection, parameters, kernel):
        for _ in range_(stripes * windows):
            ready.acquire()
            if attention:
                kernel(data, parameters)
            release_to_projection.release()

    def run_gate_split(first, rest, ready, release_to_projection, parameters, kernel):
        for _ in range_(stripes * windows):
            ready.acquire()
            kernel(first, rest, parameters)
            release_to_projection.release()

    def run_gate_cached(data, ready, release_to_projection, parameters, kernel, summaries):
        i32 = IntegerType.get_signless(32)
        for _ in range_(stripes):
            for patch in range_(windows):
                ready.acquire()
                kernel(data, parameters, summaries, arith.index_cast(i32, patch))
                release_to_projection.release()

    def run_gate_split_cached(first, rest, ready, release_to_projection, parameters, kernel, summaries):
        i32 = IntegerType.get_signless(32)
        for _ in range_(stripes):
            for patch in range_(windows):
                ready.acquire()
                kernel(first, rest, parameters, summaries, arith.index_cast(i32, patch))
                release_to_projection.release()

    def run_gate_neighbor(first, rest, ready, front_ready, front_room, release_to_projection,
                          parameters, kernel, *summaries):
        i32 = IntegerType.get_signless(32)
        for _ in range_(stripes):
            for patch in range_(windows):
                ready.acquire()
                front_ready.acquire()
                if carry:
                    kernel(first, rest, parameters, summaries[0], arith.index_cast(i32, patch))
                else:
                    kernel(first, rest, parameters)
                front_room.release()
                release_to_projection.release()

    def run_projection(data, ready, room, result, result_room, done, parameters, kernel, weight_ready):
        if weight_ready is not None:
            weight_ready.acquire()
        for _ in range_(stripes * windows * LANES):
            ready.acquire()
            result_room.acquire()
            kernel(data, result, parameters)
            room.release()
            done.release()

    def pack_column(name, output_shim, memory, tiles):
        bank_words = part * LANES // 2
        bank = Buffer(np.ndarray[(bank_words,), np.dtype[np.uint32]], tile=memory, name=f"{name}_bank")
        all_ready, bypass = Lock(memory), Lock(memory)
        drain = Flow(memory, output_shim, src_channel=5, dst_channel=0, shim_symbol=f"{name}_out")
        routes.append(drain)
        egress.append(drain)
        receives, last, links = [], [], []
        for lane, tile in enumerate(tiles):
            link = Flow(tile, memory, src_channel=0, dst_channel=lane)
            routes.append(link)
            links.append(link)
            room = Lock(memory, init=1)
            offset = lane * part // 2
            store = TensorAccessPattern((1, bank_words), offset, [1, 1, 1, part // 2], [0, 0, 0, 1])
            receives.append(DmaChannel(DMAChannelDir.S2MM, link.endpoint(memory), [
                Bd(bank, tap=store, acquires=[Acquire(room)], releases=[Release(all_ready)])
            ]))
            final = TensorAccessPattern((1, bank_words), offset + (block - 1) * words,
                                        [1, 1, 1, words], [0, 0, 0, 1])
            last.append(Bd(bank, tap=final, acquires=[Acquire(bypass, 0, greater_equal=False)],
                           releases=[Release(room)]))
        first_pixels = TensorAccessPattern((1, bank_words), 0, [1, block - 1, LANES, words],
                                             [0, words, part // 2, 1])
        first = Bd(bank, tap=first_pixels, acquires=[Acquire(all_ready, LANES)], releases=[Release(bypass, 0)])
        return links, [*receives, DmaChannel(DMAChannelDir.MM2S, drain.endpoint(memory), [first, *last])]

    first_columns = [cols_per_cluster * cluster + int(level == 32) for cluster in range(clusters)]
    project_tiles = [
        [Tile(column + group + 1, 2 + lane) for group in range(groups) for lane in range(LANES)]
        for column in first_columns
    ]
    for cluster, (first_column, columns) in enumerate(zip(first_columns, project_tiles, strict=True)):
        shim = Tile(first_column, 0, tile_type=AIETileType.ShimNOCTile)
        entry_mem, bridge = Tile(first_column, 1), Tile(first_column + 1, 1)
        gates = [Tile(first_column, 2 + k) for k in range(LANES)]
        name = f"{prefix}_{cluster}"
        west_mem = Tile(first_column - 1, 1) if level == 32 else None
        source_port, paths, dmas, arguments = make_strip_ingress(
            shim, entry_mem, gates, name=name, stride=frame[1] * channels, pixel_width=channels,
            window_height=AT_ROWS, window_width=at_width * channels, y_step=1, x_step=block * channels,
            windows=windows, split_rows=split, stripes_per_load=resident_stripes,
            split_tiles=[Tile(first_column - 1, 2 + k) for k in range(LANES)] if level == 32 else (),
            split_memory=west_mem,
        )
        ingress.append(source_port)
        routes.extend(paths)
        programs.extend(dmas[LANES:])
        transmit = Flow(bridge, columns, src_channel=0, dst_channel=0)
        routes.append(transmit)
        bridge_rx, bridge_tx = [], []

        for lane, tile in enumerate(gates):
            data, ready, room, *remaining = arguments[lane]
            crop_buffer = remaining[0] if split else data
            crop_size = raw_patch - raw_row if split else raw_patch
            gated, inactive = Lock(tile), Lock(tile)
            link = Flow(tile, bridge, src_channel=0, dst_channel=lane)
            routes.append(link)
            transfer = []
            for row in range(PJ_ROWS):
                crop = TensorAccessPattern((1, crop_size), ((row + (2 - split)) * at_width + 2) * channels,
                                           [1, 1, 1, pj_width * channels], [0, 0, 0, 1])
                lock = Acquire(inactive, 0, greater_equal=False) if row else Acquire(gated)
                recycle = Release(room) if row == PJ_ROWS - 1 else Release(inactive, 0)
                transfer.append(Bd(crop_buffer, tap=crop, acquires=[lock], releases=[recycle]))
            dmas[lane].add_channel(DmaChannel(DMAChannelDir.MM2S, link.endpoint(tile), transfer))
            programs.append(dmas[lane])
            params = Buffer(initial_value=coeff, tile=tile, name=f"{name}_gate_weights_{lane}")
            if level == 32:
                rest, front_ready, front_room = remaining
                gate_args = [data, rest, ready, front_ready, front_room, gated, params, gate]
            else:
                gate_args = [data, *remaining, ready, gated, params, gate]
            if carry:
                gate_args.append(Buffer(tensor(carry_size), tile=tile, name=f"{name}_summaries_{lane}"))
            if level == 32:
                gate_worker = run_gate_neighbor
            elif split:
                gate_worker = run_gate_split_cached if carry else run_gate_split
            else:
                gate_worker = run_gate_cached if carry else run_gate
            workers.append(Worker(gate_worker, gate_args,
                                  tile=tile, stack_size=5120, name=f"{name}_gate_{lane}"))
            staging = Buffer(tensor(proj_patch), tile=bridge, name=f"{name}_handoff_{lane}")
            accept, available = Lock(bridge, init=1), Lock(bridge)
            bridge_rx.append(DmaChannel(DMAChannelDir.S2MM, link.endpoint(bridge), [
                Bd(staging, acquires=[Acquire(accept)], releases=[Release(available)])
            ]))
            bridge_tx.append(Bd(staging, acquires=[Acquire(available)], releases=[Release(accept)]))
        programs.append(TileDma(bridge, [*bridge_rx, DmaChannel(DMAChannelDir.MM2S, transmit.endpoint(bridge), bridge_tx)]))

        collect = []
        for group in range(groups):
            column = first_column + (0 if group == 0 else group + 1)
            memory = entry_mem if group == 0 else Tile(column, 1)
            shim_out = shim if group == 0 else Tile(column, 0, tile_type=AIETileType.ShimNOCTile)
            group_tiles = columns[group * LANES:(group + 1) * LANES]
            links, dma_channels = pack_column(f"{name}_{group}", shim_out, memory, group_tiles)
            collect.extend(links)
            # Every cluster uses the same panels. Upload once and multicast the
            # matching lane's panel to its local SRAM in each cluster.
            if weight_source is not None and cluster == 0:
                home = bridge if group == 0 else memory
                weight_shim = Tile(first_column + group + 1, 0, tile_type=AIETileType.ShimNOCTile)
                panel = weights.shape[1]
                consumers = [[tiles[group * LANES + lane] for tiles in project_tiles] for lane in range(LANES)]
                upload, deliveries, weight_dmas = upload_panels(weight_shim, home, consumers, panel,
                                                                f"{name}_weight_{group}")
                routes.extend((upload, *deliveries))
                weight_routes.extend(deliveries)
                uploads.append((upload, weight_offset + group * LANES * panel, LANES * panel))
                if group == 0:
                    programs[-1].add_channels(weight_dmas)
                else:
                    dma_channels.extend(weight_dmas)
            if group == 0:
                dmas[-1].add_channels(dma_channels)
            else:
                programs.append(TileDma(memory, dma_channels))

        for lane, (tile, link, matrix) in enumerate(zip(columns, collect, weights)):
            tile_input = Buffer(tensor(proj_patch), tile=tile, name=f"{name}_project_data_{lane}")
            free, loaded = Lock(tile, init=1), Lock(tile)
            result = Buffer(tensor(part), tile=tile, name=f"{name}_result_{lane}")
            result_room, done = Lock(tile, init=1), Lock(tile)
            weight_route = weight_routes[lane] if weight_source is not None else None
            kernel_weights, weight_ready, weight_dmas = receive_panel(tile, weight_route, matrix,
                                                                       f"{name}_w_{lane}")
            programs.append(TileDma(tile, [
                *weight_dmas,
                DmaChannel(DMAChannelDir.S2MM, transmit.endpoint(tile), [
                    Bd(tile_input, acquires=[Acquire(free)], releases=[Release(loaded)])
                ]),
                DmaChannel(DMAChannelDir.MM2S, link.endpoint(tile), [
                    Bd(result, acquires=[Acquire(done)], releases=[Release(result_room)])
                ])
            ]))
            args = [tile_input, loaded, free, result, result_room, done, kernel_weights, project, weight_ready]
            workers.append(Worker(run_projection, args, tile=tile, stack_size=4096, name=f"{name}_project_{lane}"))

    def transfer(src, dst, weight_buffer, ports):
        task = TaskGroup()
        for port, (_, offset, count) in zip(ports[len(ingress) + len(egress):], uploads, strict=True):
            tap = TensorAccessPattern((1, weight_volume), offset, [1, 1, 1, count], [0, 0, 0, 1])
            port.fill(weight_buffer, tap=tap, group=task)
        source_stride, target_stride = frame[1] * channels, output_shape[1] * output_shape[2]
        stride_x = output_shape[2]
        for cluster in range(clusters):
            for strip in range(stripes):
                y = (cluster * stripes + strip) * LANES
                for group in range(groups):
                    start = output_offset + (y + 1) * target_stride + stride_x + group * out_group
                    write = TensorAccessPattern((1, output_buffer), start, [windows, LANES, block, out_group],
                                                [block * stride_x, target_stride, stride_x, 1])
                    ports[clusters + cluster * groups + group].drain(dst, tap=write, group=task, wait=True)
                if strip % resident_stripes == 0:
                    strip_rows = AT_ROWS + LANES * resident_stripes - 1
                    read = TensorAccessPattern((1, prod(frame)), y * source_stride,
                                               [1, 1, 1, strip_rows * source_stride], [0, 0, 0, 1])
                    ports[cluster].fill(src, tap=read, group=task)
        task.finish()

    def sequence(src, dst, *ports):
        transfer(src, dst, None, ports)

    def sequence_dma(src, dst, weight_buffer, *ports):
        transfer(src, dst, weight_buffer, ports)

    entries = [source, destination] if weight_source is None else [source, destination, weight_source]
    all_ports = [*ingress, *egress, *(flow for flow, _, _ in uploads)]
    runtime = Runtime(sequence if weight_source is None else sequence_dma, [*entries, *all_ports],
                      name=f"{prefix}_tail", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    return DeviceConfiguration(f"{prefix}_tail_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=tuple(FRAMES), default=8)
    pack_weights(parser.parse_args().level)
