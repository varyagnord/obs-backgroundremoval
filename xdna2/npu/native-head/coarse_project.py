"""Native MLFF4x projection into the same BO used by the stem/MLFF2x program."""
import argparse
import hashlib
import json
import shutil

import aie.iron as iron
from aie.dialects import arith
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import Buffer, CompileTime, DeviceConfiguration, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, TileDma, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from depthwise import LOW_FRAME, LOW_SIZE, POINTWISE_MATRIX_WORDS, STEM_RGB_SIZE, pointwise_parameters
from design import HERE, tensor
from mlff4_geometry import C, H, W, patch_shape, patch_elements
from panel_dma import fill_panels, receive_panel, upload_panels
from projection import attention_parameters, packed_tail_attention_weights
from strip_dma import make_strip_ingress

PATCH = patch_shape(False)
PATCH_SIZE = patch_elements(False)

def parameters(packed_mac):
    g = onnx.load(HERE.parent / "mean-only.onnx").graph
    target = next(node for node in g.node if node.name == "/mlff4x/conv_out/_conv/Conv")
    initializers = {v.name: numpy_helper.to_array(v) for v in g.initializer}
    weights, bias = [initializers[key] for key in target.input[1:]]
    if weights.shape != (32, 131, 3, 3) or bias.shape != (32,):
        raise ValueError("Unexpected MLFF4x projection geometry")
    packed = np.pad(weights, ((0, 0), (0, C - 131), (0, 0), (0, 0)))
    groups = packed.reshape(4, 8, C // 8, 8, 3, 3)
    layout = (0, 4, 5, 2, 1, 3) if packed_mac else (0, 4, 5, 2, 3, 1)
    panels = groups.transpose(layout).reshape(4, -1)
    return tuple(np.concatenate((panel, np.tile(bias[i * 8:i * 8 + 8], 8)))
                 .astype(ml_dtypes.bfloat16).view(np.uint16) for i, panel in enumerate(panels))


def packed_source_digest(coefficients):
    return hashlib.sha256(np.concatenate(coefficients).tobytes()).hexdigest()


def native_weight_panels():
    with np.load(HERE / "coarse-weights-bfp.npz", allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest(parameters(True)):
            raise ValueError("Native BFP weight panels are stale")
        return archive["left"], archive["right"]


def mlff2_low_coefficients():
    values = pointwise_parameters()[POINTWISE_MATRIX_WORDS:2 * POINTWISE_MATRIX_WORDS]
    return values.reshape(4, 5 * 64)


def mlff2_low_weight_panels():
    with np.load(HERE / "mlff2-low-bfp.npz", allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest([mlff2_low_coefficients()]):
            raise ValueError("Native MLFF2 low pointwise panels are stale")
        panels = archive["panels"]
        if panels.shape != (960,) or panels.dtype != np.dtype("<u2"):
            raise ValueError("Unexpected MLFF2 low pointwise panel layout")
        return panels


def native_panels_with_auxiliary_weights():
    auxiliary = (packed_tail_attention_weights(4), mlff2_low_weight_panels())
    return tuple(np.concatenate((panel, np.zeros((-panel.size) % 64, dtype=panel.dtype), extra))
                 for panel, extra in zip(native_weight_panels(), auxiliary, strict=True))


def make_configuration(src, dst, *, explicit=False, coordinator=None, depth: CompileTime[int], packed_mac=False, attention=False, block=8, share_patch=False, two_workers=False, native_weights=False, cycles=False, color_between=False, preproject_low=False, packed_attention=False, summary_carry=False, weight_source=None, weight_offset=0, weight_volume=0, name="program_configuration",
                       auxiliary_dma=False):
    if weight_source is not None and (not (native_weights and share_patch) or two_workers):
        raise ValueError("MLFF4x panel DMA requires the shared paired projection")
    if preproject_low and not (native_weights and share_patch and attention and block == 8 and not cycles and not color_between):
        raise ValueError("Preprojected MLFF2 low branch requires the native eight-pixel MLFF4 stage")
    packed_attention = packed_attention and preproject_low
    if summary_carry and (not packed_attention or two_workers or W != 112):
        raise ValueError("MLFF4x summary reuse requires packed attention and the native 112-pixel geometry")
    if auxiliary_dma and (not summary_carry or weight_source is None):
        raise ValueError("MLFF4x auxiliary DMA requires packed summary reuse and DMA weight panels")
    if auxiliary_dma:
        p = native_panels_with_auxiliary_weights()
    else:
        p = native_weight_panels() if native_weights else parameters(packed_mac)
    if preproject_low and not auxiliary_dma:
        low_weights = mlff2_low_weight_panels()
    workers, host_in, host_out = [], [], []
    uploads, regions, deliveries = [], [], []
    cols, rows, patches = 8, 2 if two_workers else 4, W // block
    row_blocks = H // (cols * rows)
    window_rows, window_width = (7, block + 6) if attention else (3, block + 2)
    window_row = window_width * C
    window_elements = window_rows * window_row
    out_pitch = LOW_FRAME[2] if cycles else 32
    window_output = block * out_pitch
    patch = patch_shape(attention)
    source_size = patch_elements(attention)
    resident_stripes = row_blocks if summary_carry else 1
    concat_rows = window_rows + rows * resident_stripes - 1
    routes, programs = [], []
    signature = [tensor(window_elements), tensor(window_output), *[tensor(len(w)) for w in p]]
    if attention:
        if not auxiliary_dma:
            coefficients = packed_tail_attention_weights(4) if packed_attention else attention_parameters(4)
            signature.append(tensor(len(coefficients)))
        object_name = f"coarse_attention_b{block}.o"
        if native_weights:
            object_name = "coarse_attention_native_b8_cycles.o" if cycles else "coarse_attention_native_b8.o"
            if color_between:
                object_name = "coarse_attention_native_color.o"
        if preproject_low:
            if not auxiliary_dma:
                signature.append(tensor(low_weights.size))
            object_name = ("coarse_attention_mlff2_low_packed.o" if packed_attention
                           else "coarse_attention_mlff2_low.o")
        if summary_carry:
            halo_words = window_rows * (window_width - block) * 8
            cache_width = window_width + (patches - 1) * (block + 1)
            cache_words = (window_rows - rows) * cache_width * 8
            signature.extend((tensor(halo_words), np.int32, tensor(cache_words), np.int32))
            object_name = "coarse_attention_mlff2_low_cached_dma.o" if auxiliary_dma else "coarse_attention_mlff2_low_cached.o"
        kernel = Kernel("ppmatting_mlff4_attention", str(HERE / object_name), signature)
    else:
        object_file = "coarse_project_packed.o" if packed_mac else "coarse_project.o"
        kernel = Kernel("ppmatting_mlff4_projection", str(HERE / object_file), signature)

    def run(source, target, project, *weights):
        for _ in range_(row_blocks * patches):
            x, y = source.acquire(1), target.acquire(1)
            project(x, y, *weights)
            source.release(1)
            target.release(1)

    def run_shared(data, ready, room, target, project, left_ready, right_ready, *weights):
        if left_ready is not None:
            left_ready.acquire()
            right_ready.acquire()
        for _ in range_(row_blocks * patches):
            ready.acquire()
            y = target.acquire(1)
            project(data, y, *weights)
            room.release()
            target.release(1)

    def run_cached(data, ready, room, target, project, left_ready, right_ready,
                   w0, w1, *weights_and_cache):
        *auxiliary_weights, summaries, previous_rows = weights_and_cache
        if left_ready is not None:
            left_ready.acquire()
            right_ready.acquire()
        i32 = IntegerType.get_signless(32)
        for stripe in range_(row_blocks):
            for patch in range_(patches):
                ready.acquire()
                y = target.acquire(1)
                project(data, y, w0, w1, *auxiliary_weights, summaries,
                        arith.index_cast(i32, patch), previous_rows, arith.index_cast(i32, stripe))
                room.release()
                target.release(1)

    shims = [Tile(col, 0, tile_type=AIETileType.ShimNOCTile) for col in range(cols)]
    memories = [Tile(col, 1) for col in range(cols)]
    all_lanes = [[Tile(col, 2 + (2 if two_workers else 1) * row) for row in range(rows)] for col in range(cols)]
    if weight_source is not None:
        for part, panel in enumerate(p):
            home = (cols // 2) * part
            consumers = [tile for lanes in all_lanes for tile in lanes[part::2]]
            upload, (delivery,), channels = upload_panels(
                shims[home], memories[home], [consumers], panel.size, f"mlff4_projection_weights_{part}",
                first_delivery=4,
            )
            routes.extend((upload, delivery))
            programs.append(TileDma(memories[home], channels))
            uploads.append(upload)
            deliveries.append(delivery)
            regions.append((weight_offset, panel.size))
            weight_offset += panel.size

    for column, (shim, memory, lanes) in enumerate(zip(shims, memories, all_lanes, strict=True)):
        merge = ObjectFifo(tensor(rows * window_output), name=f"coarse_output_{column}", depth=2)
        if share_patch:
            ingress_port, flows, dmas, inputs = make_strip_ingress(
                shim, memory, lanes, name=f"coarse_{column}", stride=patch[1] * C,
                window_height=window_rows, window_width=window_row, y_step=1, x_step=block * C,
                windows=patches, stripes_per_load=resident_stripes,
            )
            routes.extend(flows)
            programs.extend(dmas)
            host_in.append(ingress_port)
        else:
            feed = ObjectFifo(tensor(rows * window_elements), name=f"coarse_feed_{column}", depth=2)
            ingresses = feed.cons().split([row * window_elements for row in range(rows)],
                                          obj_types=[tensor(window_elements)] * rows, depths=[depth] * rows, tile=memory)
            inputs = [[port.cons()] for port in ingresses]
            host_in.append(feed.prod(tile=shim))
        outputs = merge.prod().join([row * window_output for row in range(rows)],
                                    obj_types=[tensor(window_output)] * rows, tile=memory,
                                    depths=[1 if attention else 2] * rows)
        host_out.append(merge.cons(tile=shim))
        for pair in range(0, rows, 1 if two_workers else 2):
            if two_workers:
                local = lanes[pair]
                storage = (local, Tile(column, 3 + 2 * pair))
                placement = [storage[0], storage[1], storage[1], storage[1]]
                group_lanes = lanes[pair:pair + 1]
            else:
                group_lanes = lanes[pair:pair + 2]
                placement = group_lanes if native_weights else [group_lanes[i // 2] for i in range(4)]
            weights, gates = [], []
            for i, (data, tile) in enumerate(zip(p, placement)):
                weight, ready, channels = receive_panel(
                    tile, deliveries[i] if deliveries else None, data, f"w_{column}_{pair}_{i}", consumers=2,
                )
                weights.append(weight)
                gates.append(ready)
                if channels:
                    programs.append(TileDma(tile, channels))
            if attention and not auxiliary_dma:
                weights.append(Buffer(initial_value=coefficients, tile=group_lanes[0], name=f"gates_{column}_{pair}"))
            if preproject_low and not auxiliary_dma:
                weights.append(Buffer(initial_value=low_weights, tile=group_lanes[1],
                                      name=f"low_weights_{column}_{pair}"))
            stack_size = 2048
            if attention:
                stack_size = 5120 if preproject_low else 4608 if block == 8 else 3584
            for i, tile in enumerate(group_lanes):
                lane = pair + i
                arguments = [*inputs[lane], outputs[lane].prod(), kernel]
                if share_patch:
                    arguments.extend(gates[:2] if native_weights else (None, None))
                arguments.extend(weights)
                compute = run_shared if share_patch else run
                if summary_carry:
                    compute = run_cached
                    arguments.extend((
                        Buffer(tensor(halo_words), tile=tile, name=f"coarse_summaries_{column}_{lane}"),
                        Buffer(tensor(cache_words), tile=tile, name=f"coarse_vertical_{column}_{lane}"),
                    ))
                workers.append(Worker(compute, arguments, tile=tile,
                                      stack_size=stack_size, name=f"coarse_{column}_{lane}"))

    def transfer(source, target, weight_buffer, ports):
        group = TaskGroup()
        fill_panels(ports[cols * 2:], regions, weight_buffer, weight_volume, group)
        source_stride = patch[1] * C
        target_stride = LOW_FRAME[1] * LOW_FRAME[2]
        for column in range(cols):
            for stripe in range(row_blocks):
                y = column * row_blocks * rows + stripe * rows
                write = TensorAccessPattern((1, LOW_SIZE + STEM_RGB_SIZE), (y + 4) * target_stride + 4 * LOW_FRAME[2],
                            [patches, rows, block, out_pitch], [block * LOW_FRAME[2], target_stride, LOW_FRAME[2], 1])
                ports[cols + column].drain(target, write, group=group, wait=True)
                if stripe % resident_stripes != 0:
                    continue
                if share_patch:
                    read = TensorAccessPattern((1, source_size), y * source_stride,
                                [1, 1, 1, concat_rows * source_stride], [0, 0, 0, 1])
                else:
                    read = TensorAccessPattern((1, source_size), y * source_stride,
                                [patches, rows, window_rows, window_row],
                                [block * C, source_stride, source_stride, 1])
                ports[column].fill(source, tap=read, group=group)
        group.finish()

    def sequence(source, target, *ports):
        transfer(source, target, None, ports)

    def sequence_dma(source, target, weight_buffer, *ports):
        transfer(source, target, weight_buffer, ports)

    entries = [src, dst] if weight_source is None else [src, dst, weight_source]
    runtime = Runtime(sequence if weight_source is None else sequence_dma, [*entries, *host_in, *host_out, *uploads],
                      name="program_sequence", implicit_configure=not explicit)
    for route in routes:
        runtime.add_flow(route)
    for program in programs:
        runtime.add_tile_dma(program)
    entries = [] if coordinator is None else coordinator if isinstance(coordinator, list) else [coordinator]
    configuration = DeviceConfiguration(name, iron.get_current_device(),
                                        workers=workers, runtimes=[runtime, *entries])
    return configuration, runtime


@iron.jit
def program(src: In, dst: Out, *, depth: CompileTime[int]):
    configuration, runtime = make_configuration(src, dst, depth=depth)
    return Program.compose([configuration], entry=runtime).resolve_program()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--depth", type=int, choices=(1, 2), default=1)
    depth = args.parse_args().depth
    path = HERE / f"coarse-project-c8d{depth}"
    path.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    design = program.specialize(src=tensor(PATCH_SIZE), dst=tensor(LOW_SIZE + STEM_RGB_SIZE), depth=depth)
    image, = (p for file in design.compile() if (p := HERE / file).suffix == ".xclbin")
    for name in ("final.xclbin", "insts.bin", "input_with_addresses.mlir"):
        shutil.copy2(image.with_name(name), path / name)
    (path / "image.json").write_text(json.dumps({"image": str(path / "final.xclbin"),
                                               "inst": str(path / "insts.bin")}) + "\n")


if __name__ == "__main__":
    main()
