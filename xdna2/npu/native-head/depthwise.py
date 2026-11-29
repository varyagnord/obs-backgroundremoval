"""Fuse all three MLFF2x depthwise branches with attention, projection and matte."""
import argparse
import json
import shutil

import aie.iron as iron
from aie.dialects import arith
from aie.ir import IntegerType
from aie.dialects.aie import AIETileType, DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DeviceConfiguration, DmaChannel, Flow, In, Kernel,
                      Lock, ObjectFifo, Out, PacketFlow, Program, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from design import CHANNELS, HERE, HEIGHT, WIDTH, OH, OW, IH, IW, OUTPUT_TILE, parameters, tensor
from ingress import PATCHES_PER_STRIPE, ROWS_PER_STRIPE
from projection import (COLOR_ELEMENTS, COLOR_WIDTH, LOW_ELEMENTS, PART_ELEMENTS, PROJECT_ROWS,
                        FEATURE_CHANNELS, attention_parameters, packed_tail_attention_weights,
                        packed_tail_weights, projection_parameters)
from tail import RGB_FRAME, RGB_SIZE
from panel_dma import fill_panels

RAW_CHANNELS = 68
RAW_FRAME = HEIGHT // 2 + 12, WIDTH // 2 + 16, RAW_CHANNELS
RAW_SIZE = int(np.prod(RAW_FRAME))
HIGH_CHANNELS = 36
STEM_PROJECT_WORDS = 4 * 5 * 64
HIGH_FRAME = RAW_FRAME[0], RAW_FRAME[1], HIGH_CHANNELS
HIGH_SIZE = int(np.prod(HIGH_FRAME))
POOL_CHANNELS = 48
POOL_FRAME = RAW_FRAME[0], RAW_FRAME[1], POOL_CHANNELS
POOL_SIZE = int(np.prod(POOL_FRAME))
STEM_MARGIN = 13
STEM_RGB_FRAME = HEIGHT + 26, WIDTH + 32, 4
STEM_RGB_SIZE = int(np.prod(STEM_RGB_FRAME))
STEM_PATCH_OFFSET = 56
STEM_PATCH_CHANNELS = 36
LOW_CHANNELS = 36
LOW_FRAME = HEIGHT // 4 + 8, WIDTH // 4 + 12, LOW_CHANNELS
LOW_SIZE = int(np.prod(LOW_FRAME))
LOW_PITCH = 64
POINTWISE_MATRIX_WORDS = 4 * (4 + 1) * 64
LOW_PATCH_WIDTH = 16
LOW_PATCH_ROWS = 10
LOW_STRIPE_WIDTH = LOW_PATCH_WIDTH + (PATCHES_PER_STRIPE - 1) * OW // 2
LOW_PATCH_SIZE = LOW_PATCH_WIDTH * LOW_PATCH_ROWS * LOW_PITCH
COLOR_STRIPE_WIDTH = (PATCHES_PER_STRIPE - 1) * 2 * OW + COLOR_WIDTH
COOK_WIDTH = 27
COOK_ROWS = 10
COOK_PAIR_ROWS = COOK_ROWS + PROJECT_ROWS
RAW_WIDTH = COOK_WIDTH + 2
RAW_ROWS = COOK_PAIR_ROWS + 2
RAW_STRIPE_WIDTH = RAW_WIDTH + (PATCHES_PER_STRIPE - 1) * OW

RAW_ROW = RAW_WIDTH * RAW_CHANNELS
COOK_ROW = COOK_WIDTH * FEATURE_CHANNELS
COOK_PATCH = COOK_ROWS * COOK_ROW
# Two rows, each aligned to 64 words with two guard panels for stream prefetch.
PROJECTION_ROW_PANELS = 3 * (FEATURE_CHANNELS // 8)
PROJECTION_CACHE_WORDS = 2 * (((PROJECTION_ROW_PANELS + 2) * 36 + 63) // 64 * 64)
ATTENTION_CARRY = COOK_ROWS * (COOK_WIDTH - OW) * 8
# The first patch supplies the full row. Later patches supply new columns and their left edge.
VERTICAL_CARRY = (COOK_ROWS - PROJECT_ROWS) * (COOK_WIDTH + (PATCHES_PER_STRIPE - 1) * (OW + 1)) * 8


def depthwise_parameters(*, wide=False):
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {name.name: numpy_helper.to_array(name) for name in graph.initializer}
    coeff = []
    for branch, channels in enumerate((32, 32, 3)):
        name = f"/mlff2x/dwconvs.{branch}/_conv/Conv"
        node = next(node for node in graph.node if node.name == name)
        weights, bias = [values[key] for key in node.input[1:]]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (weights.shape != (channels, 1, 3, 3) or bias.shape != (channels,)
                or attrs["group"] != channels or list(attrs["pads"]) != [1] * 4):
            raise ValueError(f"Unexpected geometry for {name}")
        panel = np.concatenate((weights[:, 0].transpose(1, 2, 0).reshape(9, channels), bias[None]))
        if channels == 3:
            panel = np.pad(panel, ((0, 0), (4, 1)))
        coeff.append(panel)
    if wide:
        both = np.concatenate(coeff[:2], axis=1)
        color = np.roll(coeff[2], -4, axis=1)
        coeff = [both, color]
    return np.concatenate([panel.ravel() for panel in coeff]).astype(ml_dtypes.bfloat16).view(np.uint16)


def pointwise_parameters():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    coeff = []
    for branch, channels in enumerate((32, 32, 3)):
        name = f"/mlff2x/pwconvs.{branch}/_conv/Conv"
        node = next(node for node in graph.node if node.name == name)
        weights, bias = [values[key] for key in node.input[1:]]
        if weights.shape != (channels, channels, 1, 1) or bias.shape != (channels,):
            raise ValueError(f"Unexpected pointwise matrix for {name}")
        if channels == 32:
            for panel in range(0, 32, 8):
                coeff.extend((weights[panel:panel + 8, :, 0, 0].T.ravel(), np.tile(bias[panel:panel + 8], 8)))
        else:
            coeff.extend((np.pad(weights[:, :, 0, 0].T, ((0, 0), (0, 5))).ravel(), np.pad(bias, (0, 5))))
    return np.concatenate(coeff).astype(ml_dtypes.bfloat16).view(np.uint16)


def stem_parameters():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    node = next(node for node in graph.node if node.name == "/backbone/features.0/conv/Conv")
    init = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    weights, bias = [init[key] for key in node.input[1:]]
    geometry = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if weights.shape != (32, 3, 3, 3) or bias.shape != (32,) or list(geometry["strides"]) != [2, 2]:
        raise ValueError("Unexpected PP-MattingV2 stem geometry")
    padded = np.pad(weights.transpose(2, 3, 1, 0), ((0, 0), (0, 0), (0, 1), (0, 0)))
    packed = np.pad(padded.reshape(36, 32), ((0, 4), (0, 0)))
    parts = []
    for panel in range(0, 32, 8):
        parts.extend((packed[:, panel:panel + 8].ravel(), np.tile(bias[panel:panel + 8], 8)))
    return np.concatenate(parts).astype(ml_dtypes.bfloat16).view(np.uint16)


def head_coefficients(native_head):
    coefficients = parameters()
    if native_head:
        from pack_head_weights import load_weights
        coefficients = load_weights(coefficients)
    return coefficients


def local_weight_panels(native_head=False):
    return (*packed_tail_weights(), packed_tail_attention_weights(), head_coefficients(native_head))


def window(length, offset, size):
    return TensorAccessPattern((1, length), offset, [1, 1, 1, size], [0, 0, 0, 1])


def stripe_rows(bands):
    extra = (bands - 1) * PROJECT_ROWS
    return RAW_ROWS + extra, LOW_PATCH_ROWS + extra // 2, IH + (bands - 1) * OH


def timed_channels(column, shim, memory, front, project_cores, cooked_depth, raw_depth, device_pitch, pointwise, avgpool, raw_core, split, consumer_memory, stem, reuse_rgb, tail_core, share_color=False, bands=ROWS_PER_STRIPE, direct_cooked=False, packet_color=False, raw_batch=0):
    """Construct the physical routes and rotating buffers for one column."""
    tag = f"col{column}"
    raw_stripe_rows, low_stripe_rows, color_stripe_rows = stripe_rows(bands)
    passes = Lock(memory, name=f"{tag}_pass")
    bypass = Acquire(passes, 0, greater_equal=False)
    keep = Release(passes, 0)
    ingress = Flow(shim, memory, src_channel=0, dst_channel=4, shim_symbol=f"{tag}_raw")
    row_core = front if consumer_memory else raw_core
    feed_front = Flow(memory, row_core, src_channel=0, dst_channel=0)
    if direct_cooked:
        projected = [Flow(front, core, src_channel=side, dst_channel=0)
                     for side, core in enumerate(project_cores)]
        cooked_return = None
    else:
        cooked_return = Flow(front, memory, src_channel=0, dst_channel=5)
        projected = [Flow(memory, core, src_channel=4 + side, dst_channel=0)
                     for side, core in enumerate(project_cores)]

    source_channels = (STEM_PATCH_CHANNELS if stem else POOL_CHANNELS if avgpool
                       else HIGH_CHANNELS if pointwise else RAW_CHANNELS)
    source_elements = RAW_WIDTH * source_channels
    if stem:
        in_stride = (2 * RAW_STRIPE_WIDTH + 1) * 2
        in_words = (2 * raw_stripe_rows + 1) * in_stride
    else:
        in_stride = RAW_STRIPE_WIDTH * source_channels // 2
        in_words = raw_stripe_rows * in_stride
    raw_bank = Buffer(np.ndarray[(in_words,), np.dtype[np.uint32]], tile=memory, name=f"{tag}_raw_stripe")
    raw_free = Lock(memory, init=2 if reuse_rgb else 1, name=f"{tag}_raw_free")
    raw_full = Lock(memory, name=f"{tag}_raw_full")
    rgb_routes, rgb_channels, rgb_programs, rgb_args = [], [], [], []
    color_ingress = None
    if reuse_rgb:
        rgb_available = Lock(memory, name=f"{tag}_rgb_available")
        start = STEM_MARGIN - 2
        rows_needed = start + (bands - 1) * OH + IH
        first = rows_needed * in_stride
        raw_input = [
            Bd(raw_bank, tap=window(in_words, 0, first), acquires=[Acquire(raw_free, 2)],
               releases=[Release(rgb_available)]),
            Bd(raw_bank, tap=window(in_words, first, in_words - first), acquires=[bypass],
               releases=[Release(raw_full)]),
        ]
        color_bank = raw_bank
        color_free, color_ready = raw_free, rgb_available
        color_stride, color_words = in_stride, in_words
        color_start = start * in_stride + start * 2
    else:
        if raw_batch:
            raw_input = []
            offset = 0
            for start in range(0, bands, raw_batch):
                rows = min(raw_batch, bands - start) * PROJECT_ROWS
                if start == 0:
                    rows += RAW_ROWS - PROJECT_ROWS
                count = rows * in_stride
                hold = Acquire(raw_free) if start == 0 else bypass
                raw_input.append(Bd(raw_bank, tap=window(in_words, offset, count), acquires=[hold],
                                    releases=[Release(raw_full)]))
                offset += count
        else:
            raw_input = [Bd(raw_bank, acquires=[Acquire(raw_free)], releases=[Release(raw_full)])]
        if share_color:
            color_stride = COLOR_STRIPE_WIDTH * 2
            color_words = color_stripe_rows * color_stride
            color_bank = Buffer(np.ndarray[(color_words,), np.dtype[np.uint32]], tile=memory,
                                name=f"{tag}_rgb_stripe")
            color_free, color_ready = Lock(memory, init=1), Lock(memory)
            color_start = 0
    if reuse_rgb or share_color:
        color_link = Flow(memory, tail_core, src_channel=2, dst_channel=1)
        rgb_routes.append(color_link)
        color_tap = TensorAccessPattern((1, color_words), color_start,
                          [bands, PATCHES_PER_STRIPE, IH, COLOR_WIDTH * 2],
                          [OH * color_stride, 2 * OW * 2, color_stride, 1])
        rgb_channels.append(DmaChannel(DMAChannelDir.MM2S, color_link.endpoint(memory), [
            Bd(color_bank, tap=color_tap, acquires=[Acquire(color_ready)], releases=[Release(color_free)]),
        ]))
        room, ready = Lock(tail_core, init=2), Lock(tail_core)
        rgba = [Buffer(tensor(COLOR_ELEMENTS), tile=tail_core, name=f"{tag}_color_{i}") for i in range(2)]
        rgb_programs.append(TileDma(tail_core, [DmaChannel(DMAChannelDir.S2MM, color_link.endpoint(tail_core), [
            Bd(buf, acquires=[Acquire(room)], releases=[Release(ready)]) for buf in rgba
        ])]))
        rgb_args = (room, ready, *rgba)
    raw_output = []
    if stem:
        for band in range(bands):
            for patch in range(PATCHES_PER_STRIPE):
                offset = band * 2 * PROJECT_ROWS * in_stride + patch * OW * 4
                pattern = TensorAccessPattern((1, in_words), offset,
                        [RAW_ROWS, RAW_WIDTH, 3, 6], [2 * in_stride, 4, in_stride, 1])
                acq = Acquire(raw_full) if band == 0 and patch == 0 else bypass
                last = band == bands - 1 and patch == PATCHES_PER_STRIPE - 1
                rel = Release(raw_free) if last else keep
                raw_output.append(Bd(raw_bank, tap=pattern, acquires=[acq], releases=[rel]))
    else:
        for band in range(bands):
            pattern = TensorAccessPattern((1, in_words), band * PROJECT_ROWS * in_stride,
                                          [1, PATCHES_PER_STRIPE, RAW_ROWS, source_elements // 2],
                                          [0, OW * source_channels // 2, in_stride, 1])
            first = band % raw_batch == 0 if raw_batch else band == 0
            acq = Acquire(raw_full) if first else bypass
            rel = Release(raw_free) if band == bands - 1 else keep
            raw_output.append(Bd(raw_bank, tap=pattern, acquires=[acq], releases=[rel]))

    low_routes, low_channels, low_args = [], [], []
    if pointwise:
        low_flow = Flow(memory, raw_core, src_channel=1, dst_channel=1)
        low_routes.append(low_flow)
        stride = LOW_STRIPE_WIDTH * LOW_CHANNELS // 2
        total = low_stripe_rows * stride
        low_bank = Buffer(np.ndarray[(total,), np.dtype[np.uint32]], tile=memory, name=f"{tag}_low_stripe")
        low_free = Lock(memory, init=1, name=f"{tag}_low_free")
        low_full = Lock(memory, name=f"{tag}_low_full")
        low_fill = Bd(low_bank, acquires=[Acquire(low_free)], releases=[Release(low_full)])
        if raw_batch:
            raw_input.insert(0, low_fill)
        else:
            raw_input.append(low_fill)
        low_output = []
        for band in range(bands):
            tap = TensorAccessPattern((1, total), band * (PROJECT_ROWS // 2) * stride,
                    [1, PATCHES_PER_STRIPE, LOW_PATCH_ROWS, LOW_PATCH_WIDTH * LOW_CHANNELS // 2],
                    [0, OW // 2 * LOW_CHANNELS // 2, stride, 1])
            acq = Acquire(low_full) if band == 0 else bypass
            rel = Release(low_free) if band == bands - 1 else keep
            low_output.append(Bd(low_bank, tap=tap, acquires=[acq], releases=[rel]))
        low_channels.append(DmaChannel(DMAChannelDir.MM2S, low_flow.endpoint(memory), low_output))
        low_data = Buffer(tensor(LOW_PATCH_SIZE), tile=raw_core, name=f"{tag}_low_patch")
        low_room, low_ready = Lock(raw_core, init=1), Lock(raw_core)
        layout = TensorAccessPattern((1, LOW_PATCH_SIZE), 0,
                     [1, 1, LOW_PATCH_ROWS * LOW_PATCH_WIDTH, LOW_CHANNELS], [0, 0, LOW_PITCH, 1])
        low_args = (low_data, low_room, low_ready, DmaChannel(DMAChannelDir.S2MM,
                    low_flow.endpoint(raw_core), [Bd(low_data, tap=layout,
                        acquires=[Acquire(low_room)], releases=[Release(low_ready)])]))

    if share_color:
        if packet_color:
            color_ingress = PacketFlow(8 + column, shim, memory, src_channel=1, dst_channel=3,
                                       shim_symbol=f"{tag}_rgb")
        else:
            color_ingress = Flow(shim, memory, src_channel=1, dst_channel=3, shim_symbol=f"{tag}_rgb")
        rgb_routes.append(color_ingress)
        rgb_channels.append(DmaChannel(DMAChannelDir.S2MM, color_ingress.endpoint(memory), [
            Bd(color_bank, acquires=[Acquire(color_free)], releases=[Release(color_ready)])
        ]))

    if not direct_cooked:
        cook_words = COOK_PAIR_ROWS * COOK_ROW // 2
        initial_words = COOK_PATCH // 2
        cooked_input, cooked_output = [], [[], []]
        for slot in range(cooked_depth):
            bank = Buffer(np.ndarray[(cook_words,), np.dtype[np.uint32]], tile=memory, name=f"{tag}_cooked_{slot}")
            free = Lock(memory, init=2, name=f"{tag}_cooked_free_{slot}")
            loaded = [Lock(memory, name=f"{tag}_cooked_read_{slot}_{side}") for side in range(2)]
            first = window(cook_words, 0, initial_words)
            second = window(cook_words, initial_words, cook_words - initial_words)
            cooked_input.extend((
                Bd(bank, tap=first, acquires=[Acquire(free, 2)], releases=[Release(loaded[0])]),
                Bd(bank, tap=second, acquires=[bypass], releases=[Release(loaded[1])]),
            ))
            for side in range(2):
                tap = window(cook_words, side * PROJECT_ROWS * COOK_ROW // 2, initial_words)
                cooked_output[0 if split else side].append(Bd(bank, tap=tap, acquires=[Acquire(loaded[side])],
                                              releases=[Release(free)]))

    routes = [ingress, feed_front, *projected, *low_routes, *rgb_routes]
    channels = [DmaChannel(DMAChannelDir.S2MM, ingress.endpoint(memory), raw_input),
                DmaChannel(DMAChannelDir.MM2S, feed_front.endpoint(memory), raw_output), *low_channels, *rgb_channels]
    if not direct_cooked:
        routes.append(cooked_return)
        channels.append(DmaChannel(DMAChannelDir.S2MM, cooked_return.endpoint(memory), cooked_input))
        for link, descriptors in zip(projected, cooked_output):
            channels.append(DmaChannel(DMAChannelDir.MM2S, link.endpoint(memory), descriptors))
    programs = [TileDma(memory, channels), *rgb_programs]

    row_storage = RAW_WIDTH * device_pitch
    input_rows = [Buffer(tensor(row_storage), tile=row_core, name=f"{tag}_raw_r{i}") for i in range(raw_depth)]
    layout = (TensorAccessPattern((1, row_storage), STEM_PATCH_OFFSET if stem else 0,
                                  [1, 1, RAW_WIDTH, source_channels],
                                  [0, 0, device_pitch, 1]) if device_pitch != source_channels else None)
    output_rows = [Buffer(tensor(COOK_ROW), tile=front, name=f"{tag}_cooked_r{i}") for i in range(2)]
    input_free, input_ready = Lock(row_core, init=raw_depth), Lock(row_core)
    receive = DmaChannel(DMAChannelDir.S2MM, feed_front.endpoint(row_core), [
        Bd(row, tap=layout, acquires=[Acquire(input_free)], releases=[Release(input_ready)])
        for row in input_rows
    ])
    if direct_cooked:
        rooms = [[Lock(front, init=1) for _ in output_rows] for _ in projected]
        ready = [[Lock(front) for _ in output_rows] for _ in projected]
        send = [DmaChannel(DMAChannelDir.MM2S, link.endpoint(front), [
                    Bd(row, acquires=[Acquire(present)], releases=[Release(room)])
                    for row, present, room in zip(output_rows, readiness, capacity, strict=True)
                ]) for link, readiness, capacity in zip(projected, ready, rooms, strict=True)]
        output_locks = [*rooms[0], *rooms[1], *ready[0], *ready[1]]
    else:
        output_free, output_ready = Lock(front, init=len(output_rows)), Lock(front)
        send = [DmaChannel(DMAChannelDir.MM2S, cooked_return.endpoint(front), [
            Bd(row, acquires=[Acquire(output_ready)], releases=[Release(output_free)]) for row in output_rows
        ])]
        output_locks = [output_free, output_ready]
    if split:
        prepared = Lock(row_core, name=f"{tag}_prepared")
        if consumer_memory:
            programs.extend((TileDma(raw_core, low_args[3:]), TileDma(front, [receive, *send])))
        else:
            programs.extend((TileDma(raw_core, [receive, *low_args[3:]]), TileDma(front, send)))
    else:
        prepared = None
        programs.append(TileDma(front, [receive, *send, *low_args[3:]]))
    front_args = [input_free, input_ready, *input_rows, *output_rows, *output_locks]

    project_args = []
    for side, (core, link) in enumerate(zip(project_cores, projected)):
        data = Buffer(tensor(COOK_PATCH), tile=core, name=f"{tag}_attention_input_{side}")
        free, ready = Lock(core, init=1), Lock(core)
        programs.append(TileDma(core, [
            DmaChannel(DMAChannelDir.S2MM, link.endpoint(core), [
                Bd(data, acquires=[Acquire(free)], releases=[Release(ready)])
            ])
        ]))
        project_args.append((data, free, ready))
    return ingress, routes, programs, front_args, project_args, low_args[:3], prepared, rgb_args, color_ingress


def mlff2_high_coefficients():
    return pointwise_parameters()[:POINTWISE_MATRIX_WORDS].reshape(4, 5 * 64)


def packed_mlff2_high(parameters):
    from coarse_project import packed_source_digest

    coefficients = parameters[:POINTWISE_MATRIX_WORDS].reshape(4, 5 * 64)
    with np.load(HERE / "mlff2-high-bfp.npz", allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest([coefficients]):
            raise ValueError("Native MLFF2 high pointwise panels are stale")
        panels = archive["panels"]
        if panels.shape != (960,) or panels.dtype != np.dtype("<u2"):
            raise ValueError("Unexpected MLFF2 high pointwise panel layout")
    return np.concatenate((panels, parameters[2 * POINTWISE_MATRIX_WORDS:]))


def make_configuration(source, alpha, *, explicit=False, cooked_depth: CompileTime[int], raw_depth: CompileTime[int], diagnostic: CompileTime[str], vector: CompileTime[str], pointwise: CompileTime[bool], row_mode: CompileTime[str], split: CompileTime[bool], consumer_memory: CompileTime[bool], stem: CompileTime[bool], reuse_rgb: CompileTime[bool], stem_input=None, stem_base=0, stem_frame=None, stem_volume=0, share_color=False, bands=ROWS_PER_STRIPE, wide_head=False, native_head=False, local_head_input=False, direct_cooked=False, vector_gate=False, native_projection=False, summary_carry=False,
                       weight_offset=None, weight_volume=0, preproject_low=False):
    if weight_offset is not None and not (local_head_input and share_color and native_projection and summary_carry and stem_input is not None):
        raise ValueError("Tail projection weight DMA requires shared-stem RGB and paired local projections")
    raw_batch = 1 if preproject_low and weight_offset is not None else 0
    if summary_carry and not (local_head_input and native_projection and vector_gate):
        raise ValueError("MLFF2 summary reuse requires the paired local projection with vector gates")
    if direct_cooked and not (local_head_input and pointwise and not stem):
        raise ValueError("Direct cooked rows require the native shared-stem layout")
    if local_head_input and not (share_color and not split and not diagnostic):
        raise ValueError("Local head input requires two projection workers and a separate RGB stripe")
    if share_color and (stem_input is None or reuse_rgb):
        raise ValueError("The separate RGB stripe requires an external stem input")
    wide_head = wide_head or native_head
    columns = 8
    avgpool = row_mode.startswith("pool")
    device_pitch = 96 if vector.endswith(("pad", "pipe", "pair")) else RAW_CHANNELS
    tile_rows = HEIGHT // (OH * columns)
    if tile_rows % bands:
        raise ValueError("MLFF2 stripe must divide the per-column output rows")
    raw_stripe_rows, low_stripe_rows, color_stripe_rows = stripe_rows(bands)
    patches_x = WIDTH // (2 * OW)
    work_items = tile_rows * patches_x
    dw = depthwise_parameters(wide=vector.startswith("64"))
    if pointwise:
        pw = pointwise_parameters()
        if row_mode == "fast" and preproject_low:
            pw = packed_mlff2_high(pw)
            row_mode = "packed"
        suffix = "_timed" if diagnostic == "time" else ""
        apply_low = None if preproject_low else Kernel("ppmatting_mlff2_low" + suffix, str(HERE / "pointwise.o"),
                           [tensor(LOW_PATCH_SIZE), tensor(len(pw))])
        row_suffix = "_" + row_mode if row_mode in ("fast", "packed", "pool", "poolvec", "preprojected") else suffix
        apply_high = Kernel("ppmatting_mlff2_row" + row_suffix, str(HERE / "pointwise.o"),
                            [tensor(RAW_WIDTH * device_pitch), tensor(LOW_PATCH_SIZE), tensor(len(pw)), np.int32])
    if stem:
        initial = stem_parameters()
        apply_stem = Kernel("ppmatting_stem", str(HERE / "stem.o"),
                            [tensor(RAW_WIDTH * device_pitch), tensor(len(initial))])
    if weight_offset is not None:
        left, right, attn, coeff = local_weight_panels(native_head)
    else:
        coeff = head_coefficients(native_head)
        left, right = packed_tail_weights() if native_projection else projection_parameters()
        attn = packed_tail_attention_weights() if summary_carry else attention_parameters()
    local_panels = (left, right, attn, coeff)
    dw_symbol = "ppmatting_depthwise_identity" if diagnostic == "raw" else "ppmatting_depthwise"
    if diagnostic != "raw" and vector != "8":
        dw_symbol += vector
    if diagnostic == "time":
        dw_symbol += "_timed"
    depthwise = Kernel(dw_symbol, str(HERE / "depthwise.o"),
                      [tensor(RAW_WIDTH * device_pitch)] * 3 + [tensor(COOK_ROW), tensor(len(dw))])
    if diagnostic:
        project_name = "ppmatting_inspect_timed" if diagnostic == "time" else "ppmatting_inspect_cooked"
        project_object = "depthwise.o"
    else:
        project_name = "ppmatting_project_attention"
        if native_projection:
            project_object = "projection-attention-native-vector.o" if vector_gate else "projection-attention-native.o"
        elif vector_gate:
            project_object = "projection-attention-vector-gate.o"
        else:
            project_object = "projection-attention-static.o"
    project_signature = [tensor(COOK_PATCH), tensor(LOW_ELEMENTS if split or local_head_input else PART_ELEMENTS),
                         tensor(len(left)), tensor(len(right)), tensor(len(attn))]
    if summary_carry:
        project_name = "ppmatting_project_attention_vertical"
        project_object = "projection-attention-native-cached.o"
        project_signature.extend((tensor(ATTENTION_CARRY), np.int32, np.int32, tensor(VERTICAL_CARRY), np.int32, tensor(PROJECTION_CACHE_WORDS)))
    elif split or local_head_input:
        project_name = "ppmatting_project_attention_pair"
        project_signature.append(np.int32)
    project = Kernel(project_name, str(HERE / project_object), project_signature)
    if diagnostic:
        tail_symbol = "ppmatting_tail_inspect"
    elif native_head:
        tail_symbol = "ppmatting_tail_native_wide"
    else:
        tail_symbol = "ppmatting_tail_wide" if wide_head else "ppmatting_tail_pair"
    head_width = COLOR_WIDTH if wide_head else IW
    if native_head:
        head_width = (COLOR_WIDTH + 3) // 4 * 4
    head_scratch = 3 * head_width * CHANNELS
    tail_object = "head-depthwise-native.o" if native_head else "head-depthwise.o"
    finish = Kernel(tail_symbol, str(HERE / tail_object),
                    [tensor(LOW_ELEMENTS), tensor(COLOR_ELEMENTS), tensor(2 * OUTPUT_TILE),
                     tensor(len(coeff)), tensor(head_scratch)])

    def frontend(raw_free, raw_full, cook_free, cook_full, weights, run, *rows):
        def emit(index):
            cook_free.acquire()
            run(rows[index % raw_depth], rows[(index + 1) % raw_depth],
                rows[(index + 2) % raw_depth], rows[raw_depth + index % 2], weights)
            raw_free.release()
            cook_full.release()

        for _ in range_(work_items):
            raw_full.acquire(3)
            for step in range(COOK_PAIR_ROWS):
                emit(step)
                if step < COOK_PAIR_ROWS - 1:
                    raw_full.acquire()
            raw_free.release(2)

    def frontend_pointwise(raw_free, raw_full, cook_free, cook_full, dw_weights, run,
                           low_data, low_room, low_ready, pw_weights, low_pw, high_pw, *rows):
        def prepare(index):
            offset = 2 if stem else 0
            if stem:
                rows[0](rows[offset + index % raw_depth], rows[1])
            high_pw(rows[offset + index % raw_depth], low_data, pw_weights, arith.constant(IntegerType.get_signless(32), index))

        for _ in range_(work_items):
            low_ready.acquire()
            if low_pw is not None:
                low_pw(low_data, pw_weights)
            raw_full.acquire(3)
            for i in range(3):
                prepare(i)
            for step in range(COOK_PAIR_ROWS):
                cook_free.acquire()
                offset = 2 if stem else 0
                run(rows[offset + step % raw_depth], rows[offset + (step + 1) % raw_depth],
                    rows[offset + (step + 2) % raw_depth], rows[offset + raw_depth + step % 2], dw_weights)
                raw_free.release()
                cook_full.release()
                if step < COOK_PAIR_ROWS - 1:
                    raw_full.acquire()
                    prepare(step + 3)
            low_room.release()
            raw_free.release(2)

    def frontend_direct(raw_free, raw_full, weights, run, low_data, low_room, low_ready,
                        pw_weights, low_pw, high_pw, *buffers):
        rows = buffers[:raw_depth]
        out0, out1, a0, a1, b0, b1, r0, r1, t0, t1 = buffers[raw_depth:]
        slots = ((out0, a0, b0, r0, t0), (out1, a1, b1, r1, t1))
        ty = IntegerType.get_signless(32)

        def prepare(index):
            high_pw(rows[index % raw_depth], low_data, pw_weights, arith.constant(ty, index))

        for _ in range_(work_items):
            low_ready.acquire()
            if low_pw is not None:
                low_pw(low_data, pw_weights)
            raw_full.acquire(3)
            for i in range(3):
                prepare(i)
            for step in range(COOK_PAIR_ROWS):
                out, room0, room1, ready0, ready1 = slots[step % 2]
                room0.acquire()
                room1.acquire()
                run(rows[step % raw_depth], rows[(step + 1) % raw_depth],
                    rows[(step + 2) % raw_depth], out, weights)
                raw_free.release()
                (ready0 if step < COOK_ROWS else room0).release()
                (ready1 if step >= PROJECT_ROWS else room1).release()
                if step < COOK_PAIR_ROWS - 1:
                    raw_full.acquire()
                    prepare(step + 3)
            low_room.release()
            raw_free.release(2)

    def preprocess(raw_ready, marked, low_data, low_room, low_ready, pw_weights, low_pw, high_pw, *rows):
        for _ in range_(work_items):
            low_ready.acquire()
            if low_pw is not None:
                low_pw(low_data, pw_weights)
            for index in range(RAW_ROWS):
                raw_ready.acquire()
                high_pw(rows[index % raw_depth], low_data, pw_weights,
                        arith.constant(IntegerType.get_signless(32), index))
                marked.release()
            low_room.release()

    def projector_pair(data, free, ready, out, left, right, attention, apply):
        for _ in range_(work_items):
            ready.acquire()
            result = out.acquire(1)
            apply(data, result, left, right, attention, arith.constant(IntegerType.get_signless(32), 0))
            free.release()
            ready.acquire()
            apply(data, result, left, right, attention, arith.constant(IntegerType.get_signless(32), 1))
            free.release()
            out.release(1)

    def projector(data, free, ready, out, weights_left, weights_right, attention, run):
        for _ in range_(work_items):
            ready.acquire()
            result = out.acquire(1)
            run(data, result, weights_left, weights_right, attention)
            free.release()
            out.release(1)

    def finisher(low, rgb, alpha, kernel, weights, scratch):
        for _ in range_(work_items):
            features, pixels, matte = low.acquire(1), rgb.acquire(1), alpha.acquire(1)
            kernel(features, pixels, matte, weights, scratch)
            low.release(1)
            rgb.release(1)
            alpha.release(1)

    def finisher_reuse(low, alpha, kernel, weights, scratch, rgb_room, rgb_ready, rgb0, rgb1):
        def finish_slot(rgb):
            rgb_ready.acquire()
            features, matte = low.acquire(1), alpha.acquire(1)
            kernel(features, rgb, matte, weights, scratch)
            low.release(1)
            rgb_room.release()
            alpha.release(1)

        for _ in range_(work_items // 2):
            finish_slot(rgb0)
            finish_slot(rgb1)

    def projector_local(data, free, ready, first, second, room, complete, side,
                        weights_left, weights_right, attention, run, projection_ready, saved=None, vertical=None, panel_cache=None):
        if projection_ready is not None:
            projection_ready.acquire()
        ty = IntegerType.get_signless(32)
        lane = arith.constant(ty, side)

        def produce(result, index=None):
            ready.acquire()
            room.acquire()
            if saved is None:
                run(data, result, weights_left, weights_right, attention, lane)
            else:
                width = arith.constant(ty, PATCHES_PER_STRIPE)
                patch = arith.remui(index, width)
                stripe_position = arith.remui(index, arith.constant(ty, PATCHES_PER_STRIPE * bands))
                previous_band = arith.extui(ty, arith.cmpi(arith.CmpIPredicate.uge, stripe_position, width))
                run(data, result, weights_left, weights_right, attention, saved, patch, lane, vertical, previous_band, panel_cache)
            free.release()
            complete.release()

        if saved is None:
            for _ in range_(work_items // 2):
                produce(first)
                produce(second)
        else:
            for pair in range_(work_items // 2):
                first_index = arith.muli(arith.index_cast(ty, pair), arith.constant(ty, 2))
                produce(first, first_index)
                produce(second, arith.addi(first_index, arith.constant(ty, 1)))

    def finish_local(alpha, kernel, weights, scratch, rgb_room, rgb_ready, rgb0, rgb1,
                     first, second, room0, room1, ready0, ready1, weight_ready):
        if weight_ready is not None:
            weight_ready.acquire()

        def consume(features, rgb):
            rgb_ready.acquire()
            ready0.acquire()
            ready1.acquire()
            matte = alpha.acquire(1)
            kernel(features, rgb, matte, weights, scratch)
            room0.release()
            room1.release()
            rgb_room.release()
            alpha.release(1)

        for _ in range_(work_items // 2):
            consume(first, rgb0)
            consume(second, rgb1)

    workers, flows, programs = [], [], []
    inputs, colors, outputs, weight_ports = [], [], [], []
    for col in range(columns):
        shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
        memory = Tile(col, 1)
        tail_core = Tile(col, 2)
        dw_core = Tile(col, 3)
        if local_head_input:
            tail_core, dw_core = Tile(col, 3), Tile(col, 5)
            project_cores = [Tile(col, 2), Tile(col, 4)]
        else:
            project_cores = [Tile(col, 5)] if split else [Tile(col, 4), Tile(col, 5)]
        raw_core = Tile(col, 4) if split else dw_core
        ingress, routes, dmas, front_args, project_args, low_args, prepared, rgb_args, color_ingress = timed_channels(
            col, shim, memory, dw_core, project_cores, cooked_depth, raw_depth,
            device_pitch, pointwise, avgpool, raw_core, split, consumer_memory, stem, reuse_rgb, tail_core, share_color, bands, direct_cooked, weight_offset is not None, raw_batch)
        flows.extend(routes)
        programs.extend(dmas)
        inputs.append(ingress)
        if share_color:
            colors.append(color_ingress)
        elif not reuse_rgb:
            color = ObjectFifo(tensor(COLOR_ELEMENTS), depth=2, name=f"rgb_{col}")
            colors.append(color.prod(tile=shim))
        matte = ObjectFifo(tensor(2 * OUTPUT_TILE), depth=2, name=f"alpha_{col}")
        if local_head_input:
            joined = [Buffer(tensor(LOW_ELEMENTS), tile=tail_core, name=f"head_features_{col}_{slot}")
                      for slot in range(2)]
            room = [Lock(tail_core, init=2) for _ in project_cores]
            complete = [Lock(tail_core) for _ in project_cores]
        else:
            intermediate = ObjectFifo(tensor(LOW_ELEMENTS), depth=1 if split else 2, name=f"project_{col}_combined")
            if not split:
                parts = intermediate.prod().join([0, PART_ELEMENTS], tile=memory,
                                                  obj_types=[tensor(PART_ELEMENTS)] * 2)
        outputs.append(matte.cons(tile=shim))

        w = Buffer(initial_value=dw, tile=dw_core, name=f"dw_weights_{col}")
        raw_free, raw_ready, *standing = front_args
        storage = standing[:raw_depth + 2]
        if direct_cooked:
            start = [raw_free, raw_ready, w, depthwise]
            storage = standing
        else:
            start = [raw_free, raw_ready, *standing[raw_depth + 2:], w, depthwise]
        if split:
            pw_buffer = Buffer(initial_value=pw, tile=dw_core, name=f"pw_weights_{col}")
            workers.append(Worker(preprocess, [raw_ready, prepared, *low_args, pw_buffer,
                                   apply_low, apply_high, *storage[:raw_depth]],
                                  tile=raw_core, stack_size=4096, name=f"pointwise_{col}"))
            start[1] = prepared
            producer, extra = frontend, []
        elif pointwise:
            pw_buffer = Buffer(initial_value=pw, tile=dw_core, name=f"pw_weights_{col}")
            producer = frontend_direct if direct_cooked else frontend_pointwise
            extra = [*low_args, pw_buffer, apply_low, apply_high]
            if stem:
                init = Buffer(initial_value=initial, tile=dw_core, name=f"stem_weights_{col}")
                extra.extend((apply_stem, init))
        else:
            producer, extra = frontend, []
        workers.append(Worker(producer, [*start, *extra, *storage],
                              tile=dw_core, stack_size=4096 if pointwise and not split else 2048,
                              name=f"depthwise_{col}"))
        neighbor = tail_core if local_head_input else raw_core if split else project_cores[0]
        tags = ("projection_left", "projection_right", "attention_weights", "head_weights")
        right_owner = tail_core if local_head_input else project_cores[-1]
        tiles = (neighbor, right_owner, neighbor, tail_core)
        projection_ready = None
        if weight_offset is None:
            wleft, wright, aw, weights = (
                Buffer(initial_value=panel, tile=tile, name=f"{tag}_{col}")
                for panel, tile, tag in zip(local_panels, tiles, tags, strict=True)
            )
        else:
            # Queue the one-time upload on the same shim channel that sends RGB stripes.
            upload = PacketFlow(col, shim, tail_core, src_channel=1, dst_channel=0,
                                shim_symbol=f"mlff2_weights_{col}_in")
            flows.append(upload)
            weight_ports.append(upload)
            buffers = [Buffer(tensor(panel.size), tile=tail_core, name=f"{tag}_{col}")
                       for panel, tag in zip(local_panels, tags, strict=True)]
            wleft, wright, aw, weights = buffers
            projection_ready, neutral = Lock(tail_core), Lock(tail_core)
            descriptors = [
                Bd(buffer, acquires=[Acquire(neutral, 0, greater_equal=False)],
                   releases=[Release(neutral, 0)])
                for buffer in buffers[:-1]
            ]
            # Both projection tiles and the mask worker wait for the final descriptor.
            descriptors.append(Bd(buffers[-1], acquires=[Acquire(neutral, 0, greater_equal=False)],
                                  releases=[Release(projection_ready, 3)]))
            programs.append(TileDma(tail_core, [
                DmaChannel(DMAChannelDir.S2MM, upload.endpoint(tail_core), descriptors),
            ]))
        if split:
            args = [*project_args[0], intermediate.prod(), wleft, wright, aw, project]
            workers.append(Worker(projector_pair, args, tile=project_cores[0], stack_size=6400,
                                  name=f"attention_pair_{col}"))
        else:
            for i, core in enumerate(project_cores):
                if local_head_input:
                    fn = projector_local
                    target = [*joined, room[i], complete[i], i]
                else:
                    fn = projector
                    target = [parts[i].prod()]
                args = [*project_args[i], *target, wleft, wright, aw, project]
                if local_head_input:
                    args.append(projection_ready)
                if summary_carry:
                    args.append(Buffer(tensor(ATTENTION_CARRY), tile=core, name=f"mlff2_summary_{col}_{i}"))
                    args.append(Buffer(tensor(VERTICAL_CARRY), tile=core, name=f"mlff2_vertical_{col}_{i}"))
                    args.append(Buffer(tensor(PROJECTION_CACHE_WORDS), tile=core, name=f"mlff2_panels_{col}_{i}"))
                workers.append(Worker(fn, args,
                                      tile=core, stack_size=6400, name=f"attention_{col}_{i}"))
        scratch = Buffer(tensor(head_scratch), tile=tail_core, name=f"head_scratch_{col}")
        if local_head_input:
            owner = finish_local
            args = [matte.prod(), finish, weights, scratch, *rgb_args, *joined, *room, *complete, projection_ready]
        elif reuse_rgb or share_color:
            owner = finisher_reuse
            args = [intermediate.cons(), matte.prod(), finish, weights, scratch, *rgb_args]
        else:
            owner = finisher
            args = [intermediate.cons(), color.cons(), matte.prod(), finish, weights, scratch]
        workers.append(Worker(owner, args, tile=tail_core, stack_size=8192, name=f"head_{col}"))

    def sequence(packed, alpha, *ports):
        if stem_input is None:
            high_source = packed
        else:
            high_source, *ports = ports
        group = TaskGroup()
        high_size = POOL_SIZE if avgpool else HIGH_SIZE
        source_size = high_size + LOW_SIZE if pointwise else RAW_SIZE
        source_channels = POOL_CHANNELS if avgpool else HIGH_CHANNELS if pointwise else RAW_CHANNELS
        in_shape = (1, LOW_SIZE + STEM_RGB_SIZE if stem or stem_input is not None else source_size + RGB_SIZE)
        raw_stride = RAW_FRAME[1] * source_channels
        low_stride = LOW_FRAME[1] * LOW_CHANNELS
        rgb_stride = (STEM_RGB_FRAME[1] if stem or stem_input is not None else RGB_FRAME[1]) * 4
        if weight_offset is not None:
            uploads, ports = ports[-columns:], ports[:-columns]
            regions = []
            offset = weight_offset
            for panel in local_panels:
                regions.append((offset, panel.size))
                offset += panel.size
            for upload in uploads:
                fill_panels([upload] * len(regions), regions, high_source, weight_volume, group)
        features, rgb, mask = ports[:columns], ports[columns:-columns], ports[-columns:]
        for col in range(columns):
            for yy in range(0, tile_rows, bands):
                for xx in range(0, patches_x, PATCHES_PER_STRIPE):
                    y, x = (col * tile_rows + yy) * OH, xx * 2 * OW
                    if stem:
                        tap_feature = TensorAccessPattern(in_shape, LOW_SIZE + y * rgb_stride + x * 4,
                                [1, 1, 2 * raw_stripe_rows + 1, (2 * RAW_STRIPE_WIDTH + 1) * 4], [0, 0, rgb_stride, 1])
                        delta = STEM_MARGIN - 2
                        color_offset = LOW_SIZE + (y + delta) * rgb_stride + (x + delta) * 4
                    elif stem_input is not None:
                        pitch = stem_frame[1] * stem_frame[2]
                        base = stem_base + y // 2 * pitch + x // 2 * stem_frame[2]
                        tap_feature = TensorAccessPattern((1, stem_volume), base,
                            [1, raw_stripe_rows, RAW_STRIPE_WIDTH, HIGH_CHANNELS], [0, pitch, stem_frame[2], 1])
                        delta = STEM_MARGIN - 2
                        color_offset = LOW_SIZE + (y + delta) * rgb_stride + (x + delta) * 4
                    else:
                        tap_feature = TensorAccessPattern(in_shape, y // 2 * raw_stride + x // 2 * source_channels,
                                      [1, 1, raw_stripe_rows, RAW_STRIPE_WIDTH * source_channels], [0, 0, raw_stride, 1])
                        color_offset = source_size + y * rgb_stride + x * 4
                    tap_color = TensorAccessPattern(in_shape, color_offset,
                                [bands, PATCHES_PER_STRIPE, IH, COLOR_WIDTH * 4],
                                [OH * rgb_stride, 2 * OW * 4, rgb_stride, 1])
                    tap_mask = TensorAccessPattern((1, HEIGHT * WIDTH), y * WIDTH + x,
                               [bands, PATCHES_PER_STRIPE * 2, OH, OW],
                               [OH * WIDTH, OW, WIDTH, 1])
                    mask[col].drain(alpha, tap_mask, group=group, wait=True)
                    if not raw_batch:
                        features[col].fill(high_source, tap=tap_feature, group=group)
                    if pointwise:
                        offset = (0 if stem or stem_input is not None else high_size) + y // 4 * low_stride + x // 4 * LOW_CHANNELS
                        low_tap = TensorAccessPattern(in_shape, offset,
                                    [1, 1, low_stripe_rows, LOW_STRIPE_WIDTH * LOW_CHANNELS], [0, 0, low_stride, 1])
                        features[col].fill(packed, tap=low_tap, group=group)
                    if raw_batch:
                        features[col].fill(high_source, tap=tap_feature, group=group)
                    if share_color:
                        color_stripe = TensorAccessPattern(in_shape, color_offset,
                                [1, 1, color_stripe_rows, COLOR_STRIPE_WIDTH * 4],
                                [0, 0, rgb_stride, 1])
                        rgb[col].fill(packed, tap=color_stripe, group=group)
                    elif not reuse_rgb:
                        rgb[col].fill(packed, tap_color, group=group)
        group.finish()

    runtime = Runtime(sequence, [source, alpha, *([] if stem_input is None else [stem_input]), *inputs, *colors, *outputs, *weight_ports], name="graph_sequence", implicit_configure=not explicit)
    for route in flows:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    configuration = DeviceConfiguration("graph_configuration", iron.get_current_device(),
                                        workers=workers, runtimes=[runtime])
    return configuration, runtime


@iron.jit
def graph(source: In, alpha: Out, *, cooked_depth: CompileTime[int], raw_depth: CompileTime[int], diagnostic: CompileTime[str], vector: CompileTime[str], pointwise: CompileTime[bool], row_mode: CompileTime[str], split: CompileTime[bool], consumer_memory: CompileTime[bool], stem: CompileTime[bool], reuse_rgb: CompileTime[bool]):
    configuration, runtime = make_configuration(source, alpha, cooked_depth=cooked_depth, raw_depth=raw_depth, diagnostic=diagnostic, vector=vector, pointwise=pointwise, row_mode=row_mode, split=split, consumer_memory=consumer_memory, stem=stem, reuse_rgb=reuse_rgb)
    return Program.compose([configuration], entry=runtime).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cooked-depth", type=int, choices=(1, 2), default=1)
    parser.add_argument("--diagnostic", choices=("raw", "cooked", "time"))
    parser.add_argument("--vector", choices=("8", "32", "32pieces", "8pad", "16pad", "32pad", "32pipe"), default="8")
    parser.add_argument("--pointwise", action="store_true")
    parser.add_argument("--row-mode", choices=("standard", "fast", "pool", "poolvec"), default="standard")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--consumer-memory", action="store_true")
    parser.add_argument("--stem", action="store_true")
    parser.add_argument("--reuse-rgb", action="store_true")
    args = parser.parse_args()
    if args.reuse_rgb and not args.stem:
        parser.error("RGB reuse needs the original RGB resident in SRAM")
    if args.stem and (args.row_mode != "poolvec" or not args.pointwise or args.split or args.diagnostic):
        parser.error("Stem fusion requires the local pointwise graph with vectorized RGB pooling")
    if args.consumer_memory and not args.split:
        parser.error("Neighbor layout requires split workers")
    if args.split and (not args.pointwise or args.diagnostic):
        parser.error("Split workers require the pointwise mask graph")
    if args.row_mode != "standard" and (not args.pointwise or args.diagnostic):
        parser.error("Row optimizations require the pointwise mask graph")
    if args.pointwise and (args.vector not in ("32pad", "32pipe") or args.diagnostic not in (None, "time")):
        parser.error("Pointwise fusion uses the aligned 32-lane depthwise layout")
    path = HERE / (f"depthwise-c8d{args.cooked_depth}" + (f"-{args.diagnostic}" if args.diagnostic else "")
                    + (f"-v{args.vector}" if args.vector != "8" else "")
                    + ("-pointwise" if args.pointwise else "")
                    + (f"-{args.row_mode}" if args.row_mode != "standard" else "")
                    + ("-split" if args.split else "")
                    + ("-consumer" if args.consumer_memory else "") + ("-stem" if args.stem else "")
                    + ("-rgb-sram" if args.reuse_rgb else ""))
    path.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    if args.stem:
        input_size = LOW_SIZE + STEM_RGB_SIZE
    elif args.pointwise:
        input_size = (POOL_SIZE if args.row_mode.startswith("pool") else HIGH_SIZE) + LOW_SIZE + RGB_SIZE
    else:
        input_size = RAW_SIZE + RGB_SIZE
    design = graph.specialize(source=tensor(input_size), alpha=tensor(HEIGHT * WIDTH),
                              cooked_depth=args.cooked_depth, raw_depth=4, diagnostic=args.diagnostic or "",
                              vector=args.vector, pointwise=args.pointwise, row_mode=args.row_mode,
                              split=args.split, consumer_memory=args.consumer_memory, stem=args.stem, reuse_rgb=args.reuse_rgb)
    image, = (p for file in design.compile() if (p := HERE / file).suffix == ".xclbin")
    for name in ("final.xclbin", "insts.bin", "input_with_addresses.mlir"):
        shutil.copy2(image.with_name(name), path / name)
    (path / "image.json").write_text(json.dumps({"image": str(path / "final.xclbin"),
                                                "inst": str(path / "insts.bin"),
                                                "gather": True, "tail": True, "depthwise": True, "pointwise": args.pointwise,
                                                "avgpool": args.row_mode.startswith("pool"), "stem": args.stem, "reuse_rgb": args.reuse_rgb}) + "\n")


if __name__ == "__main__":
    main()
