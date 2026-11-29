"""AIE2P projection feeding the final matte through a MemTile, without external staging."""
import argparse
import json
import shutil

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

from design import CHANNELS, HERE, HEIGHT, WIDTH, OH, OW, IH, IW, OUTPUT_TILE, parameters, tensor
from tail import LO_H, LO_W, LO_CHANNELS, RGB_FRAME, RGB_SIZE
from ingress import ROWS_PER_STRIPE, PATCHES_PER_STRIPE, stripe_ingress

FEATURE_CHANNELS = 72
FEATURE_FRAME = HEIGHT // 2 + 6, WIDTH // 2 + 10, FEATURE_CHANNELS
FEATURE_SIZE = int(np.prod(FEATURE_FRAME))
ATTENTION_FRAME = HEIGHT // 2 + 10, WIDTH // 2 + 14, FEATURE_CHANNELS
ATTENTION_SIZE = int(np.prod(ATTENTION_FRAME))
INPUT_WIDTH = 26
OUTPUT_WIDTH = LO_W + OW // 2
COLOR_WIDTH = IW + OW
PROJECT_ROWS = LO_H // 2
PARENT_ROWS = LO_H + 2
PATCH_ROWS = PROJECT_ROWS + 2
CONV_ELEMENTS = PATCH_ROWS * INPUT_WIDTH * FEATURE_CHANNELS
PART_ELEMENTS = PROJECT_ROWS * OUTPUT_WIDTH * LO_CHANNELS
LOW_ELEMENTS = LO_H * OUTPUT_WIDTH * LO_CHANNELS
COLOR_ELEMENTS = IH * COLOR_WIDTH * 4
PARENT_ELEMENTS = 2 * CONV_ELEMENTS


def projection_parameters():
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    convolution = next(n for n in graph.node if n.name == "/mlff2x/conv_out/_conv/Conv")
    values = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    weights, bias = [values[name] for name in convolution.input[1:]]
    if weights.shape != (16, 67, 3, 3) or bias.shape != (16,):
        raise ValueError("Unexpected model projection weights")
    weights = np.pad(weights, ((0, 0), (0, FEATURE_CHANNELS - 67), (0, 0), (0, 0)))
    return tuple(np.concatenate((weights[output:output + 8].transpose(2, 3, 1, 0).ravel(),
                                 np.tile(bias[output:output + 8], 8)))
                 .astype(ml_dtypes.bfloat16).view(np.uint16) for output in (0, 8))


TAIL_BFP_WEIGHTS = HERE / "mlff2-projection-bfp.npz"
ATTENTION_LEVELS = (2, 4, 8, 16, 32)
TAIL_ATTENTION_WORDS = 2 * 448 + 64  # Two aligned layers and the stream guard.


def pack_tail_weights():
    from coarse_project import packed_source_digest
    from mlff16_front import pack_pointwise

    original = projection_parameters()
    left, right = [panel[:-64].reshape(-1, 8, 8).transpose(0, 2, 1).reshape(-1, 64)
                   for panel in original]
    paired = np.stack((left, right), axis=1).ravel()
    panels = np.concatenate((original[0][-64:], paired))[None, :]
    reordered = pack_pointwise({"projection": panels}, {"projection": 1}, 64, "mlff8_front_pack.o")
    np.savez(TAIL_BFP_WEIGHTS, left=reordered["projection"], right=original[1][-64:],
             source_sha256=packed_source_digest(original))


def packed_tail_weights():
    from coarse_project import packed_source_digest

    with np.load(TAIL_BFP_WEIGHTS, allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest(projection_parameters()):
            raise ValueError("Stale MLFF2 BFP16 projection weights")
        return archive["left"], archive["right"]


def attention_parameters(stage=2):
    graph = onnx.load(HERE.parent / "mean-only.onnx").graph
    values = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    packed = []
    branches = 2 if stage == 32 else 3
    for index, channels in enumerate((2 * branches, branches)):
        name = f"/mlff{stage}x/conv_atten/conv_atten.{index}/_conv/Conv"
        node = next(node for node in graph.node if node.name == name)
        weights, bias = [values[item] for item in node.input[1:]]
        if weights.shape != (branches, channels, 3, 3) or bias.shape != (branches,):
            raise ValueError(f"Unexpected attention weights for {name}")
        weights = np.pad(weights, ((0, 8 - branches), (0, 8 - channels), (0, 0), (0, 0)))
        packed.extend((weights.transpose(2, 3, 1, 0).ravel(), np.tile(np.pad(bias, (0, 8 - branches)), 8)))
    return np.concatenate(packed).astype(ml_dtypes.bfloat16).view(np.uint16)


def pack_tail_attention_weights(level=2):
    from coarse_project import packed_source_digest
    from mlff16_front import pack_pointwise

    original = attention_parameters(level)
    layers = original.reshape(2, 10 * 64)
    weights = layers[:, :-64].reshape(2, 9, 8, 8).transpose(0, 1, 3, 2).reshape(2, -1)
    panels = np.concatenate((layers[:, -64:], weights), axis=1)
    packed = pack_pointwise({"attention": panels}, {"attention": 1}, 64, "mlff8_front_pack.o")
    np.savez(HERE / f"mlff{level}-attention-bfp.npz", weights=packed["attention"],
             source_sha256=packed_source_digest([original]))


def packed_tail_attention_weights(level=2):
    from coarse_project import packed_source_digest

    with np.load(HERE / f"mlff{level}-attention-bfp.npz", allow_pickle=False) as archive:
        if archive["source_sha256"].item() != packed_source_digest([attention_parameters(level)]):
            raise ValueError(f"Stale MLFF{level} BFP16 attention weights")
        weights = archive["weights"]
        if weights.shape != (TAIL_ATTENTION_WORDS,) or weights.dtype != np.uint16:
            raise ValueError(f"Unexpected MLFF{level} BFP16 attention weight layout")
        return weights


@iron.jit
def pipeline(source: In, alpha: Out, *, columns: CompileTime[int], depth: CompileTime[int],
             gates: CompileTime[bool], stripes: CompileTime[bool], shared: CompileTime[bool], attention: CompileTime[bool], timers: CompileTime[bool], lane_variant: CompileTime[str]):
    patch_rows = PATCH_ROWS + 4 if attention else PATCH_ROWS
    input_width = 27 if attention else INPUT_WIDTH
    feature_frame, feature_size = (ATTENTION_FRAME, ATTENTION_SIZE) if attention else (FEATURE_FRAME, FEATURE_SIZE)
    conv_elements = patch_rows * input_width * FEATURE_CHANNELS
    count = HEIGHT // OH // columns * (WIDTH // (2 * OW))
    coeff = parameters()
    left, right = projection_parameters()
    symbol = "ppmatting_project_attention" if attention else "ppmatting_project_gates" if gates else "ppmatting_project"
    weight_args = [tensor(len(left)), tensor(len(right))]
    if attention:
        attn = attention_parameters()
        weight_args.append(tensor(len(attn)))
    object_name = "projection-attention-timers" if timers else "projection-attention" if attention else "projection"
    object_name += f"-{lane_variant}.o" if lane_variant else ".o"
    project = Kernel(symbol, str(HERE / object_name),
                     [tensor(conv_elements), tensor(PART_ELEMENTS), *weight_args])
    types = [tensor(LOW_ELEMENTS), tensor(COLOR_ELEMENTS), tensor(OUTPUT_TILE),
             tensor(len(coeff)), tensor(3 * IW * CHANNELS)]
    if timers:
        path = str(HERE / "head-timers.o")
        finishers = [Kernel("ppmatting_tail_measure", path, types)] * 2
    else:
        head_file = "head-paired-dual-ring-bfp-lanes.o" if lane_variant else "head-paired-dual-ring-bfp.o"
        path = str(HERE / head_file)
        finishers = [Kernel(name, path, types) for name in ("ppmatting_tail", "ppmatting_tail_rhs")]
    workers, feature_ports, color_ports, matte_ports = [], [], [], []
    flows, programs = [], []

    def produce(inputs, outputs, w0, w1, apply):
        for _ in range_(count):
            data, result = inputs.acquire(1), outputs.acquire(1)
            apply(data, result, w0, w1)
            inputs.release(1)
            outputs.release(1)

    def produce_stripe(data, free, ready, outputs, w0, w1, apply):
        for _ in range_(count):
            ready.acquire()
            result = outputs.acquire(1)
            apply(data, result, w0, w1)
            free.release()
            outputs.release(1)

    def produce_attention(data, free, ready, outputs, w0, w1, attention_weights, apply):
        for _ in range_(count):
            ready.acquire()
            result = outputs.acquire(1)
            apply(data, result, w0, w1, attention_weights)
            free.release()
            outputs.release(1)

    def finish(lo, rgb, out, weights, scratch, apply):
        for _ in range_(count):
            features, pixels, mask = lo.acquire(1), rgb.acquire(1), out.acquire(1)
            apply(features, pixels, mask, weights, scratch)
            lo.release(1)
            rgb.release(1)
            out.release(1)

    for col in range(columns):
        shim = Tile(col, 0, tile_type=AIETileType.ShimNOCTile)
        memory = Tile(col, 1)
        project_cores = [Tile(col, 4 + r) for r in range(2)]
        if stripes:
            shim_flow, next_flows, incoming, next_programs = stripe_ingress(
                shim, memory, project_cores, channels=FEATURE_CHANNELS, width=input_width,
                rows=patch_rows, vertical_hop=PROJECT_ROWS, horizontal_hop=OW)
            feature_ports.append(shim_flow)
            flows.extend([shim_flow, *next_flows])
            programs.extend(next_programs)
        else:
            feature = ObjectFifo(tensor(PARENT_ELEMENTS), depth=depth, name=f"projection_input_{col}")
            feature_ports.append(feature.prod(tile=shim))
            inputs = feature.cons().split([0, CONV_ELEMENTS], tile=memory,
                                          obj_types=[tensor(CONV_ELEMENTS)] * 2, depths=[1, 1])
        color = ObjectFifo(tensor(COLOR_ELEMENTS), depth=depth, name=f"rgb_{col}")
        matte = ObjectFifo(tensor(2 * OUTPUT_TILE), depth=depth, name=f"alpha_{col}")
        intermediate = ObjectFifo(tensor(LOW_ELEMENTS), depth=depth, name=f"projection_to_matte_{col}")
        color_ports.append(color.prod(tile=shim))
        matte_ports.append(matte.cons(tile=shim))

        parts = intermediate.prod().join([0, PART_ELEMENTS], tile=memory,
                                          obj_types=[tensor(PART_ELEMENTS)] * 2)
        masks = matte.prod().join([0, OUTPUT_TILE], tile=memory, obj_types=[tensor(OUTPUT_TILE)] * 2)
        if shared:
            common_left = Buffer(initial_value=left, tile=project_cores[0], name=f"proj_left_{col}")
            common_right = Buffer(initial_value=right, tile=project_cores[1], name=f"proj_right_{col}")
        if attention:
            attention_weights = Buffer(initial_value=attn, tile=project_cores[0], name=f"attention_{col}")
        for row in range(2):
            core = project_cores[row]
            if shared:
                x, y = common_left, common_right
            else:
                x = Buffer(initial_value=left, tile=core, name=f"proj_left_{col}_{row}")
                y = Buffer(initial_value=right, tile=core, name=f"proj_right_{col}_{row}")
            if attention:
                producer = produce_attention
                arguments = [*incoming[row], parts[row].prod(), x, y, attention_weights, project]
            elif stripes:
                producer, arguments = produce_stripe, [*incoming[row], parts[row].prod(), x, y, project]
            else:
                producer, arguments = produce, [inputs[row].cons(), parts[row].prod(), x, y, project]
            workers.append(Worker(producer, arguments, tile=core,
                                  name=f"project_{col}_{row}", stack_size=6400 if attention else 2048))

            core = Tile(col, 2 + row)
            weights = Buffer(initial_value=coeff, tile=core, name=f"head_weights_{col}_{row}")
            scratch = Buffer(types[4], tile=core, name=f"head_rows_{col}_{row}")
            workers.append(Worker(finish, [intermediate.cons(), color.cons(), masks[row].prod(),
                                           weights, scratch, finishers[row]],
                                  tile=core, name=f"finish_{col}_{row}", stack_size=8192))

    def sequence(packed, output, *ports):
        group = TaskGroup()
        tile_rows = HEIGHT // (OH * columns)
        band = WIDTH // OW
        feat_stride = feature_frame[1] * FEATURE_CHANNELS
        rgb_stride = RGB_FRAME[1] * 4
        in_shape = (1, feature_size + RGB_SIZE)
        for col, (features, rgb, matte) in enumerate(zip(*[ports[i:i + columns]
                                                             for i in (0, columns, 2 * columns)])):
            y = col * tile_rows * OH
            if stripes:
                stripe_rows = patch_rows + PROJECT_ROWS * ROWS_PER_STRIPE
                stripe_width = input_width + (PATCHES_PER_STRIPE - 1) * OW
                for yy in range(0, tile_rows, ROWS_PER_STRIPE):
                    for xx in range(0, band // 2, PATCHES_PER_STRIPE):
                        high_y, high_x = y + yy * OH, xx * 2 * OW
                        low_offset = high_y // 2 * feat_stride + high_x // 2 * FEATURE_CHANNELS
                        feature_tap = TensorAccessPattern(in_shape, low_offset,
                                        [1, 1, stripe_rows, stripe_width * FEATURE_CHANNELS],
                                        [0, 0, feat_stride, 1])
                        color_offset = feature_size + high_y * rgb_stride + high_x * 4
                        color_tap = TensorAccessPattern(in_shape, color_offset,
                                        [ROWS_PER_STRIPE, PATCHES_PER_STRIPE, IH, COLOR_WIDTH * 4],
                                        [OH * rgb_stride, 2 * OW * 4, rgb_stride, 1])
                        mask_tap = TensorAccessPattern((1, HEIGHT * WIDTH), high_y * WIDTH + high_x,
                                        [ROWS_PER_STRIPE, PATCHES_PER_STRIPE * 2, OH, OW],
                                        [OH * WIDTH, OW, WIDTH, 1])
                        matte.drain(output, mask_tap, group=group, wait=True)
                        features.fill(packed, tap=feature_tap, group=group)
                        rgb.fill(packed, color_tap, group=group)
            else:
                matte.drain(output, TensorAccessPattern((1, HEIGHT * WIDTH), y * WIDTH,
                            [tile_rows, band, OH, OW], [OH * WIDTH, OW, WIDTH, 1]),
                            group=group, wait=True)
                for band_row in range(tile_rows):
                    offset = (y // 2 + band_row * OH // 2) * feat_stride
                    features.fill(packed, TensorAccessPattern(in_shape, offset,
                                  [band // 2, 2, PATCH_ROWS, INPUT_WIDTH * FEATURE_CHANNELS],
                                  [OW * FEATURE_CHANNELS, PROJECT_ROWS * feat_stride, feat_stride, 1]),
                                  group=group)
                rgb.fill(packed, TensorAccessPattern(in_shape, FEATURE_SIZE + y * rgb_stride,
                         [tile_rows, band // 2, IH, COLOR_WIDTH * 4],
                         [OH * rgb_stride, 2 * OW * 4, rgb_stride, 1]), group=group)
        group.finish()

    runtime = Runtime(sequence, [source, alpha, *feature_ports, *color_ports, *matte_ports])
    for flow in flows:
        runtime.add_flow(flow)
    for program in programs:
        runtime.add_tile_dma(program)
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--depth", type=int, choices=[1, 2], default=2)
    parser.add_argument("--gates", action="store_true")
    parser.add_argument("--stripes", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--timers", action="store_true")
    parser.add_argument("--label", choices=["reuse", "o3", "baseline", "packed", "lanes", "static"])
    parser.add_argument("--pack-tail-weights", action="store_true")
    parser.add_argument("--pack-tail-attention-weights", nargs="*", type=int, choices=ATTENTION_LEVELS)
    args = parser.parse_args()
    if args.pack_tail_weights:
        pack_tail_weights()
    if args.pack_tail_attention_weights is not None:
        for level in args.pack_tail_attention_weights or (2,):
            pack_tail_attention_weights(level)
    if args.pack_tail_weights or args.pack_tail_attention_weights is not None:
        return
    if args.timers and not args.attention:
        parser.error("Tile cycle counters are available for the fused attention build")
    if args.attention and not (args.stripes and args.shared):
        parser.error("The fused attention schedule requires stripe DMA and shared weights")
    if args.stripes and args.columns != 8:
        parser.error("The strip DMA schedule is configured for eight columns")
    build = HERE / (f"projection-c{args.columns}d{args.depth}" + ("-gates" if args.gates else "") + ("-stripes" if args.stripes else "")
                    + ("-shared" if args.shared else "") + ("-attention" if args.attention else "")
                    + ("-timers" if args.timers else "")
                    + (f"-{args.label}" if args.label else ""))
    build.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    design = pipeline.specialize(source=tensor((ATTENTION_SIZE if args.attention else FEATURE_SIZE) + RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
                                 columns=args.columns, depth=args.depth, gates=args.gates, stripes=args.stripes, shared=args.shared, attention=args.attention, timers=args.timers, lane_variant=args.label if args.label in ("lanes", "static") else "")
    image, = (p for file in design.compile() if (p := HERE / file).suffix == ".xclbin")
    for name in ("final.xclbin", "insts.bin", "input_with_addresses.mlir"):
        shutil.copy2(image.with_name(name), build / name)
    manifest = {"image": str(build / "final.xclbin"), "inst": str(build / "insts.bin"),
                "gather": True, "tail": True, "projection": True, "gates": args.gates, "stripes": args.stripes, "attention": args.attention}
    (build / "image.json").write_text(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    main()
