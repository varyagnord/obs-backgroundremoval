"""Fused PP-MattingV2 head. Only feature and alpha buffers cross the shim."""
import argparse
import json
import os
from pathlib import Path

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

HERE = Path(__file__).resolve().parent
HEIGHT, WIDTH = 256, 448
OH, OW = 8, 16
IH, IW, CHANNELS = 12, 22, 24
TILES = (HEIGHT // OH) * (WIDTH // OW)
INPUT_TILE, OUTPUT_TILE = IH * IW * CHANNELS, OH * OW
PADDED_HEIGHT, PADDED_WIDTH = HEIGHT + 4, WIDTH + 6
ROW_STRIDE = PADDED_WIDTH * CHANNELS
IMAGE_INPUT = PADDED_HEIGHT * ROW_STRIDE
IMAGE_OUTPUT = HEIGHT * WIDTH


def tensor(elements):
    return np.ndarray[(elements,), np.dtype[np.uint16]]


def pack_conv(weights, input_channels):
    weights = np.pad(weights, ((0, 0), (0, input_channels - weights.shape[1]), (0, 0), (0, 0)))
    return weights.transpose(2, 3, 1, 0).ravel()


def parameters():
    model = onnx.load(HERE.parent / "stages-v2/7-head.onnx")
    graph = model.graph
    conv = [node for node in graph.node if node.op_type == "Conv"]
    values = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    first, second, last = [[values[name] for name in node.input[1:]] for node in conv]
    assert first[0].shape == (8, 19, 3, 3)
    assert second[0].shape == (8, 8, 3, 3)
    assert last[0].shape == (1, 8, 1, 1)
    packed = np.concatenate([pack_conv(first[0], CHANNELS), pack_conv(second[0], 8),
                             np.tile(first[1], 4), np.tile(second[1], 4), last[0].ravel(),
                             np.zeros(24, dtype=np.float32)])
    return packed.astype(ml_dtypes.bfloat16).view(np.uint16)


@iron.jit
def head(source: In, alpha: Out, *, columns: CompileTime[int], depth: CompileTime[int],
         gather: CompileTime[bool], logits: CompileTime[bool], rows: CompileTime[int], bfp: CompileTime[bool]):
    core_count = columns * rows
    count = TILES // core_count
    coeff = parameters()
    workers, fills, drains = [], [], []
    args = tensor(INPUT_TILE), tensor(OUTPUT_TILE), tensor(coeff.size)
    apply = Kernel("ppmatting_head", str(HERE / ("head-logit.o" if logits else "head-bfp.o" if bfp else "head.o")), list(args))

    def work(read, write, weights, convolve):
        for _ in range_(count):
            src = read.acquire(1)
            dst = write.acquire(1)
            convolve(src, dst, weights)
            read.release(1)
            write.release(1)

    for index in range(core_count):
        column, row = divmod(index, rows)
        shim = Tile(column, 0, tile_type=AIETileType.ShimNOCTile)
        core = Tile(column, 2 + row)
        feed = ObjectFifo(args[0], depth=depth, name=f"features_{index}")
        drain = ObjectFifo(args[1], depth=depth, name=f"alpha_{index}")
        weights = Buffer(initial_value=coeff, tile=core, name=f"head_weights_{index}")
        fills.append(feed.prod(tile=shim))
        drains.append(drain.cons(tile=shim))
        workers.append(Worker(work, [feed.cons(), drain.prod(), weights, apply], tile=core,
                              name=f"head_core_{index}", stack_size=8192))

    def sequence(input_bo, output_bo, *links):
        group = TaskGroup()
        for index, (feed, drain) in enumerate(zip(links[:core_count], links[core_count:])):
            def pattern(tile):
                return TensorAccessPattern((1, TILES * tile), index * count * tile,
                                           [1, 1, count, tile], [0, 0, tile, 1])
            if gather:
                tile_rows = HEIGHT // (OH * core_count)
                start = index * tile_rows * OH
                feature_tap = TensorAccessPattern((1, IMAGE_INPUT), start * ROW_STRIDE,
                    [tile_rows, WIDTH // OW, IH, IW * CHANNELS],
                    [OH * ROW_STRIDE, OW * CHANNELS, ROW_STRIDE, 1])
                alpha_tap = TensorAccessPattern((1, IMAGE_OUTPUT), start * WIDTH,
                    [tile_rows, WIDTH // OW, OH, OW], [OH * WIDTH, OW, WIDTH, 1])
            else:
                feature_tap, alpha_tap = pattern(INPUT_TILE), pattern(OUTPUT_TILE)
            drain.drain(output_bo, alpha_tap, group=group, wait=True)
            feed.fill(input_bo, feature_tap, group=group, wait=False)
        group.finish()

    runtime = Runtime(sequence, [source, alpha, *fills, *drains])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--rows", type=int, choices=[1, 2], default=1)
    parser.add_argument("--depth", type=int, choices=[1, 2], default=2)
    parser.add_argument("--gather", action="store_true")
    parser.add_argument("--logits", action="store_true")
    parser.add_argument("--bfp", action="store_true")
    args = parser.parse_args()
    cache = HERE / (f"c{args.columns}d{args.depth}" + (f"r{args.rows}" if args.rows > 1 else "") + ("-gather" if args.gather else "") + ("-logits" if args.logits else "") + ("-bfp" if args.bfp else ""))
    cache.mkdir(exist_ok=True)
    os.environ["NPU_CACHE_HOME"] = str(cache)
    set_current_device(from_name("npu2", n_cols=8))
    specialization = head.specialize(source=tensor(IMAGE_INPUT if args.gather else TILES * INPUT_TILE),
                                    alpha=tensor(IMAGE_OUTPUT), columns=args.columns,
                                    depth=args.depth, gather=args.gather, logits=args.logits, rows=args.rows, bfp=args.bfp)
    files = tuple(map(Path, specialization.compile()))
    image, = (file for file in files if file.suffix == ".xclbin")
    (cache / "image.json").write_text(json.dumps({"image": str(image),
                                                  "inst": str(image.with_name("insts.bin")),
                                                  "gather": args.gather}) + "\n")


if __name__ == "__main__":
    main()
