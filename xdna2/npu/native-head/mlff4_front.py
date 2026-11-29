"""Build the three MLFF4x input branches into a direct DDR scatter."""
from dataclasses import dataclass, replace
from math import prod

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import Buffer, DeviceConfiguration, Kernel, ObjectFifo, Runtime, TaskGroup, TileDma, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from depthwise import LOW_SIZE, STEM_MARGIN, STEM_RGB_FRAME, STEM_RGB_SIZE, stem_parameters
from design import HERE, tensor
from mlff4_geometry import C, H, W, patch_elements
from panel_dma import fill_panels, receive_panel, upload_panels
from strip_dma import make_strip_ingress

BLOCK, ROWS, LANES = 8, 2, 4
PATCHES = W // BLOCK
HIGH = H + 2, W + 2, 64
LOW = H // 2 + 2, W // 2 + 2, 64
LOW_OFFSET = prod(HIGH)
FEATURE_INPUT = LOW_OFFSET + prod(LOW)
STEM_FEATURE_INPUT = prod(LOW)
PAD = 3
OUT_STRIDE = (W + 2 * PAD) * C
FRAME_OUT = patch_elements(True)


@dataclass(frozen=True)
class Branch:
    name: str
    frame: tuple
    offset: int
    input_rows: int
    input_width: int
    step_y: int
    step_x: int
    count: int
    output_offset: int
    stack: int

    @property
    def step(self):
        return self.frame[2]

    @property
    def stride(self):
        return self.frame[1] * self.step


BRANCHES = (
    Branch("high", HIGH, 0, 4, 10, ROWS, BLOCK, 64, 0, 10240),
    Branch("low", LOW, LOW_OFFSET, 3, 6, ROWS // 2, BLOCK // 2, 64, 64, 13312),
    Branch("rgb", STEM_RGB_FRAME, LOW_SIZE + (STEM_MARGIN - 4) * (STEM_RGB_FRAME[1] + 1) * 4,
           16, 40, ROWS * 4, BLOCK * 4, 4, 128, 4096),
)



def rgb_offset(padding):
    margin = STEM_MARGIN - padding
    return LOW_SIZE + margin * (STEM_RGB_FRAME[1] + 1) * 4


STEM_HIGH = Branch("stem_high", STEM_RGB_FRAME, rgb_offset(7), 19, 44,
                   ROWS * 4, BLOCK * 4, 64, 0, 22016)


def backbone_weights():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    data = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    node = next(n for n in graph.node if n.name == "/backbone/features.1/conv/Conv")
    weight, bias = [data[key] for key in node.input[1:]]
    if weight.shape != (64, 32, 3, 3) or bias.shape != (64,):
        raise ValueError("Unexpected second backbone convolution geometry")
    panels = weight.transpose(2, 3, 1, 0).reshape(288, 8, 8).transpose(1, 0, 2).reshape(8, -1)
    groups = np.concatenate((panels, np.tile(bias.reshape(8, 8), (1, 8))), axis=1).reshape(2, -1)
    return stem_parameters(), *(w.astype(ml_dtypes.bfloat16).view(np.uint16) for w in groups)


def coefficients():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    nodes = {n.name: n for n in graph.node}
    initializers = {x.name: numpy_helper.to_array(x) for x in graph.initializer}

    def conv(branch, index, shape):
        name = f"/mlff4x/{branch}.{index}/_conv/Conv"
        weights, bias = [initializers[x] for x in nodes[name].input[1:]]
        if weights.shape != shape or bias.shape != (shape[0],):
            raise ValueError(f"Unexpected coefficients for {name}")
        return weights, bias

    result = []
    for index, width in enumerate((64, 64, 3)):
        point, bias = conv("pwconvs", index, (width, width, 1, 1))
        depth, bias_depth = conv("dwconvs", index, (width, 1, 3, 3))
        if width == 64:
            panels = point.reshape(8, 8, 64).transpose(0, 2, 1).reshape(8, 512)
            packed = np.concatenate((panels, np.tile(bias.reshape(8, 8), (1, 8))), axis=1).ravel()
            dw = depth.reshape(width, 9).T.ravel()
        else:
            packed = np.concatenate((np.pad(point.reshape(3, 3).T, ((0, 0), (0, 5))).ravel(),
                                     np.pad(bias, (0, 5))))
            dw = np.pad(depth.reshape(width, 9).T, ((0, 0), (0, 5))).ravel()
            bias_depth = np.pad(bias_depth, (0, 5))
        result.append(np.concatenate((packed, dw, bias_depth)).astype(ml_dtypes.bfloat16).view(np.uint16))
    return result


def make_configuration(features, rgb, branches, *, column_counts=(4, 3, 1), share_stripes=False, keep_high=False, stem_high=False, merge_rgb=False, horizontal=1,
                       weight_source=None, weight_offset=0, weight_volume=0):
    if weight_source is not None and (not share_stripes or stem_high or merge_rgb):
        raise ValueError("MLFF4x input panel DMA requires the three shared-stripe branches")
    if sum(column_counts) != 8 or len(column_counts) != (2 if merge_rgb else 3) or any(c < 1 for c in column_counts):
        raise ValueError("The branches must share all eight columns")
    weights = coefficients()
    if stem_high:
        if not share_stripes or keep_high:
            raise ValueError("The RGB stem requires shared ingress and its own pointwise schedule")
        geometry = (STEM_HIGH, replace(BRANCHES[1], offset=0), BRANCHES[2])
        backbone = backbone_weights()
    else:
        geometry = BRANCHES
        backbone = ()
    if merge_rgb:
        geometry = (replace(STEM_HIGH, name="stem_color", count=72, stack=24576), replace(BRANCHES[1], offset=0, output_offset=72))
        backbone = (*backbone, weights[2])
        weights = weights[:2]
    workers, ingress, egress, schedule = [], [], [], []
    routes, programs = [], []
    uploads, regions = [], []
    total_stripes = H // (ROWS * LANES)

    def compute(source, target, parameters, kernel, begin, stripes, first_x, end_x, *scratch):
        i32 = IntegerType.get_signless(32)
        for y in range_(begin, begin + stripes * ROWS * LANES, ROWS * LANES):
            for x in range_(first_x, end_x, BLOCK):
                src, dst = source.acquire(1), target.acquire(1)
                kernel(src, dst, parameters, arith.index_cast(i32, y), arith.index_cast(i32, x), *scratch)
                source.release(1)
                target.release(1)

    def compute_shared(data, ready, room, target, parameters, kernel, begin, stripes, first_x, end_x, weights_ready, *scratch):
        if weights_ready is not None:
            weights_ready.acquire()
        i32 = IntegerType.get_signless(32)
        for y in range_(begin, begin + stripes * ROWS * LANES, ROWS * LANES):
            for x in range_(first_x, end_x, BLOCK):
                ready.acquire()
                dst = target.acquire(1)
                kernel(data, dst, parameters, arith.index_cast(i32, y), arith.index_cast(i32, x), *scratch)
                room.release()
                target.release(1)

    column = 0
    for spec, ncols, coeff in zip(geometry, column_counts, weights):
        input_count = spec.input_rows * spec.input_width * spec.step
        output_count = ROWS * BLOCK * spec.count
        carry_size = spec.input_rows * 2 * spec.count if keep_high and spec.name == "high" else 0
        kernel_name = "high_reuse" if carry_size else spec.name
        signature = [tensor(input_count), tensor(output_count), tensor(len(coeff)), np.int32, np.int32]
        if carry_size:
            signature.append(tensor(carry_size))
        use_stem = spec.name in ("stem_high", "stem_color")
        if use_stem:
            signature.extend(tensor(len(w)) for w in backbone)
        invoke = Kernel(f"ppmatting_mlff4_{kernel_name}", str(HERE / "mlff4_front.o"), signature)
        x_bands = horizontal if spec.name == "stem_color" else 1
        if ncols % x_bands:
            raise ValueError("Stem columns must be divisible by the number of horizontal bands")
        y_bands = ncols // x_bands
        tiles = [[Tile(c, lane + 2) for lane in range(LANES)] for c in range(column, column + ncols)]
        delivery = None
        for sub in range(ncols):
            row, col = divmod(sub, x_bands)
            first = row * total_stripes // y_bands
            end = (row + 1) * total_stripes // y_bands
            first_patch = col * PATCHES // x_bands
            last_patch = (col + 1) * PATCHES // x_bands
            patch_count = last_patch - first_patch
            shim = Tile(column, 0, tile_type=AIETileType.ShimNOCTile)
            mem = Tile(column, 1)
            lanes = tiles[sub]
            # RGB already occupies all 16 shim descriptors in this topology.
            if weight_source is not None and spec.name != "rgb" and sub == 0:
                consumers = [tile for group in tiles for tile in group]
                upload, (delivery,), channels = upload_panels(
                    shim, mem, [consumers], coeff.size, f"mlff4_front_weights_{spec.name}", first_delivery=4,
                )
                routes.extend((upload, delivery))
                programs.append(TileDma(mem, channels))
                uploads.append(upload)
                regions.append((weight_offset, coeff.size))
                weight_offset += coeff.size
            receive = ObjectFifo(tensor(LANES * output_count), depth=2, name=f"{spec.name}_out_{column}")
            if share_stripes:
                span = ((patch_count - 1) * spec.step_x + spec.input_width) * spec.step
                port, flows, dmas, inputs = make_strip_ingress(
                    shim, mem, lanes, name=f"front_{column}", stride=span, window_height=spec.input_rows,
                    window_width=spec.input_width * spec.step, y_step=spec.step_y, x_step=spec.step_x * spec.step,
                    windows=patch_count,
                )
                ingress.append(port)
                routes.extend(flows)
                programs.extend(dmas)
            else:
                feed = ObjectFifo(tensor(LANES * input_count), depth=2, name=f"{spec.name}_in_{column}")
                ins = feed.cons().split([i * input_count for i in range(LANES)], tile=mem,
                                        obj_types=[tensor(input_count)] * LANES)
                inputs = [[item.cons()] for item in ins]
                ingress.append(feed.prod(tile=shim))
            outs = receive.prod().join([i * output_count for i in range(LANES)], tile=mem,
                                       obj_types=[tensor(output_count)] * LANES)
            groups = []
            if use_stem:
                for n in range(0, len(lanes), 2):
                    left, right = lanes[n:n+2]
                    values = [coeff, *backbone]
                    homes = [right, left, left, right] + ([left] if merge_rgb else [])
                    groups.append([Buffer(initial_value=w, tile=home, name=f"stem4_{column}_{n}_{i}")
                                   for i, (w, home) in enumerate(zip(values, homes))])
            for lane, tile in enumerate(lanes):
                weights_ready = None
                if use_stem:
                    coeff_buffer, *extra = groups[lane // 2]
                else:
                    coeff_buffer, weights_ready, channels = receive_panel(
                        tile, delivery, coeff, f"{spec.name}_parameters_{column}_{lane}",
                    )
                    if channels:
                        programs.append(TileDma(tile, channels))
                    extra = []
                start_row = (first * LANES + lane) * ROWS
                args = [*inputs[lane], outs[lane].prod(), coeff_buffer, invoke, start_row, end - first, first_patch * BLOCK, last_patch * BLOCK]
                if share_stripes:
                    args.append(weights_ready)
                if carry_size:
                    args.append(Buffer(tensor(carry_size), tile=tile, name=f"high_overlap_{column}_{lane}"))
                workers.append(Worker(compute_shared if share_stripes else compute, [*args, *extra],
                                      tile=tile, stack_size=spec.stack, name=f"{spec.name}_{column}_{lane}"))
            egress.append(receive.cons(tile=shim))
            schedule.append((spec, first, end, first_patch, patch_count))
            column += 1

    # Scatter each branch into its channel range, then wait for all columns.
    def transfer(features, rgb, branches, packed, ports):
        group = TaskGroup()
        fill_panels(ports[len(ingress) + len(egress):], regions, packed, weight_volume, group)
        for column, (spec, first, end, first_patch, patch_count) in enumerate(schedule):
            rgb_input = spec.name in ("rgb", "stem_high", "stem_color")
            source = rgb if rgb_input else features
            size = LOW_SIZE + STEM_RGB_SIZE if rgb_input else STEM_FEATURE_INPUT if stem_high else FEATURE_INPUT
            for stripe in range(first, end):
                y = stripe * ROWS * LANES
                offset = spec.offset + stripe * LANES * spec.step_y * spec.stride + first_patch * spec.step_x * spec.step
                if share_stripes:
                    height = spec.input_rows + (LANES - 1) * spec.step_y
                    width = ((patch_count - 1) * spec.step_x + spec.input_width) * spec.step
                    take = TensorAccessPattern((1, size), offset, [1, 1, height, width], [0, 0, spec.stride, 1])
                else:
                    take = TensorAccessPattern((1, size), offset,
                        [patch_count, LANES, spec.input_rows, spec.input_width * spec.step],
                        [spec.step_x * spec.step, spec.step_y * spec.stride, spec.stride, 1])
                place = TensorAccessPattern(
                    (1, FRAME_OUT), (y + PAD) * OUT_STRIDE + (PAD + first_patch * BLOCK) * C + spec.output_offset,
                    [patch_count, LANES * ROWS, BLOCK, spec.count], [BLOCK * C, OUT_STRIDE, C, 1],
                )
                ports[8 + column].drain(branches, tap=place, group=group, wait=True)
                ports[column].fill(source, tap=take, group=group)
        group.finish()

    def sequence(features, rgb, branches, *ports):
        transfer(features, rgb, branches, None, ports)

    def sequence_dma(features, rgb, branches, packed, *ports):
        transfer(features, rgb, branches, packed, ports)

    entries = [features, rgb, branches] if weight_source is None else [features, rgb, branches, weight_source]
    runtime = Runtime(sequence if weight_source is None else sequence_dma, [*entries, *ingress, *egress, *uploads],
                      name="mlff4_inputs", implicit_configure=False)
    for route in routes:
        runtime.add_flow(route)
    for program in programs:
        runtime.add_tile_dma(program)
    cfg = DeviceConfiguration("mlff4_front", iron.get_current_device(), workers=workers, runtimes=[runtime])
    return cfg, runtime
