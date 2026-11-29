"""Backbone pooling and the 1856-to-256 DPP pointwise projection."""
from math import prod

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, DeviceConfiguration, Flow, Kernel, ObjectFifo, Runtime, TaskGroup, TileDma, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from coarse_project import packed_source_digest
from design import HERE, tensor
import dpp_attention
from dpp_attention import receive
from dpp_tail import CHANNELS, H, W, MID
from mlff16_front import pack_pointwise
import mlff16_front
import mlff4_front
import mlff32_front
import mlff8_front
from panel_dma import receive_panel, upload_panels
from strip_dma import make_strip_ingress

CONCAT_CH = 1856
CONCAT_OFFSET = dpp_attention.SOURCE_SIZE
STEM = (64, 112, 64)
STEM_OFFSET = CONCAT_OFFSET + H * W * CONCAT_CH
SOURCE_SIZE = STEM_OFFSET + prod(STEM)
WEIGHT_FILE = HERE / "dpp-neck-weights.npz"
STEM_NAME = "/backbone/features.1/relu/Relu_output_0"


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    node = next(n for n in graph.node if MID in n.output)
    w, b = [values[k] for k in node.input[1:]]
    if w.shape != (CHANNELS, CONCAT_CH, 1, 1) or b.shape != (CHANNELS,):
        raise ValueError("Unexpected DPP conv_mid shape")
    panels = w.reshape(CHANNELS // 8, 8, CONCAT_CH // 8, 8).transpose(0, 2, 1, 3).reshape(CHANNELS // 8, -1)
    return np.concatenate((np.tile(b.reshape(-1, 8), (1, 8)), panels), axis=1
                          ).astype(ml_dtypes.bfloat16).view(np.uint16)


def pack_weights():
    matrices = coefficients()
    bank = pack_pointwise({"mid": matrices}, {"mid": 16}, 232, "dpp_neck_pack.o")
    np.savez(WEIGHT_FILE, **bank, source_sha256=packed_source_digest([matrices.ravel()]))


def rows(window, ready, room, out, kernel):
    for _ in range_(W):
        ready.acquire()
        dst = out.acquire(1)
        kernel(window, dst)
        room.release()
        out.release(1)


def make_average_configuration(data, source8, source16, source32, *, high32_padded=False, stem=None):
    runtime, workers, _ = make_average_schedule(data, source8, source16, source32, high32_padded=high32_padded, stem=stem)
    return DeviceConfiguration("dpp_pyramid_average_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


def make_average_schedule(data, source8, source16, source32, *, high32_padded=False, stem=None,
                          name="dpp_pyramid_average", levels=range(4), first_column=0):
    high32 = mlff32_front.HIGH_PADDED if high32_padded else mlff32_front.HIGH
    stem_frame = mlff4_front.HIGH if stem is not None else STEM
    stem_start = (stem_frame[1] + 1) * stem_frame[2] if stem is not None else STEM_OFFSET
    stem_size = mlff4_front.FEATURE_INPUT if stem is not None else SOURCE_SIZE
    geometries = (
        (stem_frame, stem_start, stem_size, 16, 2, 0),
        (mlff8_front.HIGH, mlff8_front.HIGH[2] * (mlff8_front.HIGH[1] + 1),
         mlff8_front.SOURCE_SIZE, 8, 2, 64),
        (mlff16_front.HIGH, mlff16_front.HIGH[2] * (mlff16_front.HIGH[1] + 1),
         mlff16_front.SOURCE_SIZE, 4, 1, 320),
        (high32, high32[2] * (high32[1] + 1) if high32_padded else 0, prod(high32), 2, 1, 832),
    )
    routes, programs, workers, ingress, egress, layouts = [], [], [], [], [], []
    col = first_column
    for i in levels:
        frame, offset, volume, scale, groups, channel_begin = geometries[i]
        ch = frame[2]
        lanes = H // groups
        pitch = frame[1] * ch
        kernel = Kernel(f"ppmatting_dpp_neck_{ch}", str(HERE / "dpp_neck.o"),
                        [tensor(scale * scale * ch), tensor(ch)])
        for group in range(groups):
            shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
            memory = Tile(col, 1)
            tiles = [Tile(col, lane + 2) for lane in range(lanes)]
            port, streams, dmas, data_slots = make_strip_ingress(
                shim, memory, tiles, name=f"dpp_avg_{col}", stride=pitch, window_height=scale,
                window_width=scale * ch, y_step=scale, x_step=scale * ch, windows=W,
                pixel_width=ch if scale * ch // 2 > 1023 else None,
            )
            routes.extend(streams)
            programs.extend(dmas)
            ingress.append(port)
            result = ObjectFifo(tensor(lanes * ch), depth=2, name=f"dpp_avg_out_{col}")
            sinks = result.prod().join([lane * ch for lane in range(lanes)], tile=memory,
                                       obj_types=[tensor(ch)] * lanes, depths=[1] * lanes)
            egress.append(result.cons(tile=shim))
            y = group * lanes
            for lane, tile in enumerate(tiles):
                args = [*data_slots[lane], sinks[lane].prod(), kernel]
                workers.append(Worker(rows, args, tile=tile, stack_size=2048, name=f"dpp_avg_{col}_{lane}"))
            layouts.append((i, offset + y * scale * pitch, volume, scale * lanes * pitch,
                            CONCAT_OFFSET + y * W * CONCAT_CH + channel_begin, lanes, ch))
            col += 1

    def sequence(buffer, high8, high16, high32, *ports, defer_wait=False):
        tasks = TaskGroup()
        if stem is not None:
            stem_source, *ports = ports
        else:
            stem_source = buffer
        source = [stem_source, high8, high16, high32]
        for c, (i, offset, volume, count, start, lanes, ch) in enumerate(layouts):
            write = TensorAccessPattern((1, SOURCE_SIZE), start, [1, W, lanes, ch],
                                        [0, CONCAT_CH, W * CONCAT_CH, 1])
            feed = TensorAccessPattern((1, volume), offset, [1, 1, 1, count], [0, 0, 0, 1])
            ports[len(layouts) + c].drain(buffer, tap=write, group=tasks, wait=True)
            ports[c].fill(source[i], tap=feed, group=tasks)
        if defer_wait:
            return tasks
        tasks.finish()

    runtime = Runtime(sequence, [data, source8, source16, source32, *([] if stem is None else [stem]), *ingress, *egress],
                      name=name, implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in programs:
        runtime.add_tile_dma(dma)
    return runtime, workers, sequence


def project(source, ready, room, out, weights, compute, weight_ready):
    if weight_ready is not None:
        weight_ready.acquire()
    for _ in range_(H):
        ready.acquire()
        target = out.acquire(1)
        compute(source, target, weights)
        room.release()
        out.release(1)


def load_mid_weights():
    with np.load(WEIGHT_FILE, allow_pickle=False) as f:
        if f["source_sha256"].item() != packed_source_digest([coefficients().ravel()]):
            raise ValueError("Stale DPP conv_mid weights")
        return np.stack([f[f"mid{i}"] for i in range(16)])


def make_mid_configuration(data, *, multicast=2, weight_offset=None, weight_volume=0):
    runtime, workers, _ = make_mid_schedule(data, multicast=multicast, weight_offset=weight_offset, weight_volume=weight_volume)
    return DeviceConfiguration("dpp_conv_mid_cfg", iron.get_current_device(), workers=workers, runtimes=[runtime]), runtime


def make_mid_schedule(data, *, multicast=2, weight_offset=None, weight_volume=0):
    packed = load_mid_weights()
    workers, routes, dmas, ingress, egress, uploads = [], [], [], [], [], []
    row_size, slice_width = CONCAT_CH * W, 16
    slice_size = slice_width * W
    LANES = 4
    columns = [[Tile(c, lane + 2) for lane in range(LANES)] for c in range(4)]
    shims = [Tile(c, 0, tile_type=AIETileType.ShimNOCTile) for c in range(4)]
    compute = Kernel("ppmatting_dpp_conv_mid", str(HERE / "dpp_mid.o"),
                     [tensor(row_size), tensor(slice_size), tensor(len(packed[0]))])
    for i, col in enumerate(columns):
        if i % multicast == 0:
            group = sum(columns[i:i+multicast], [])
            flow = Flow(shims[i], group, src_channel=0, dst_channel=0, shim_symbol=f"dpp_mid_input_{i}")
            routes.append(flow)
            ingress.append(flow)
        result = ObjectFifo(tensor(slice_size * LANES), depth=2, name=f"dpp_mid_out_{i}")
        memory = Tile(i, 1)
        outputs = result.prod().join([p * slice_size for p in range(LANES)], tile=memory,
                                      obj_types=[tensor(slice_size)] * LANES, depths=[1] * LANES)
        egress.append(result.cons(tile=shims[i]))
        deliveries = [None] * LANES
        if weight_offset is not None:
            upload, deliveries, channels = upload_panels(shims[i], memory, col, packed.shape[1],
                                                         f"dpp_mid_weights_{i}")
            routes.extend((upload, *deliveries))
            dmas.append(TileDma(memory, channels))
            uploads.append(upload)
        for lane, tile in enumerate(col):
            raw = Buffer(tensor(row_size), tile=tile, name=f"dpp_mid_input_{i}_{lane}")
            room, ready, dma = receive(tile, raw, flow)
            weights, weight_ready, channels = receive_panel(
                tile, deliveries[lane], packed[i * LANES + lane], f"dpp_mid_weights_{i}_{lane}",
            )
            dmas.append(TileDma(tile, [dma, *channels]))
            args = [raw, ready, room, outputs[lane].prod(), weights, compute, weight_ready]
            workers.append(Worker(project, args, tile=tile, stack_size=2048, name=f"dpp_mid_{i}_{lane}"))

    def sequence(buffer, *ports, before_projection=None):
        tasks = TaskGroup()
        count = LANES * packed.shape[1]
        for i, port in enumerate(ports[len(ingress) + len(egress):]):
            tap = TensorAccessPattern((1, weight_volume), weight_offset + i * count,
                                      [1, 1, 1, count], [0, 0, 0, 1])
            port.fill(buffer, tap=tap, group=tasks)
        if before_projection is not None:
            before_projection()
        for i in range(len(egress)):
            tap = TensorAccessPattern((1, SOURCE_SIZE), i * LANES * slice_width, [H, LANES, W, slice_width],
                                      [W * CHANNELS, slice_width, CHANNELS, 1])
            ports[len(ingress) + i].drain(buffer, tap=tap, group=tasks, wait=True)
        tap = TensorAccessPattern((1, SOURCE_SIZE), CONCAT_OFFSET, [1, 1, 1, H * row_size], [0, 0, 0, 1])
        for port in ports[:len(ingress)]:
            port.fill(buffer, tap=tap, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [data, *ingress, *egress, *uploads],
                      name="dpp_conv_mid", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return runtime, workers, sequence


if __name__ == "__main__":
    pack_weights()
