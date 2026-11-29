"""Move half-pixel upsampling, RGB concatenation and the head into one XDNA program."""
import argparse
import json
import shutil
from pathlib import Path

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import numpy as np

from design import CHANNELS, HERE, HEIGHT, WIDTH, OH, OW, IH, IW, INPUT_TILE, OUTPUT_TILE, TILES, parameters, tensor

LO_CHANNELS, RGB_CHANNELS = 16, 4
LO_H, LO_W = IH // 2 + 2, IW // 2 + 2
LO_FRAME = HEIGHT // 2 + 4, WIDTH // 2 + 5, LO_CHANNELS
RGB_FRAME = HEIGHT + 4, WIDTH + 6, RGB_CHANNELS
LO_SIZE, RGB_SIZE = int(np.prod(LO_FRAME)), int(np.prod(RGB_FRAME))


@iron.jit
def tail(source: In, alpha: Out, *, columns: CompileTime[int], depth: CompileTime[int],
         variant: CompileTime[str], rows: CompileTime[int]):
    weights = parameters()
    paired = "paired" in variant
    low_width = LO_W + (OW // 2 if paired else 0)
    rgb_width = IW + (OW if paired else 0)
    types = [tensor(LO_H * low_width * LO_CHANNELS), tensor(IH * rgb_width * RGB_CHANNELS),
             tensor(OUTPUT_TILE), tensor(len(weights)),
             tensor(3 * IW * CHANNELS if "ring" in variant else INPUT_TILE)]
    path = str(HERE / f"head{variant}.o")
    fn = Kernel("ppmatting_tail", path, types)
    right = Kernel("ppmatting_tail_rhs", path, types) if paired else None
    workers, feature_ports, color_ports, matte_ports = [], [], [], []

    def work(lo, rgb, out, coeff, scratch, kernel):
        for _ in range_(TILES // (columns * rows)):
            features, pixels, mask = lo.acquire(1), rgb.acquire(1), out.acquire(1)
            kernel(features, pixels, mask, coeff, scratch)
            lo.release(1)
            rgb.release(1)
            out.release(1)

    for column in range(columns):
        shim = Tile(column, 0, tile_type=AIETileType.ShimNOCTile)
        memory = Tile(column, 1)
        sizes = LO_H * low_width * LO_CHANNELS, IH * rgb_width * RGB_CHANNELS, OUTPUT_TILE
        factors = (1, 1, rows) if paired else (rows, rows, rows)
        low, rgb, matte = [ObjectFifo(tensor(factor * size), depth=depth, name=f"{name}_{column}")
                           for factor, size, name in zip(factors, sizes, ("low_features", "rgb", "matte"))]
        feature_ports.append(low.prod(tile=shim))
        color_ports.append(rgb.prod(tile=shim))
        matte_ports.append(matte.cons(tile=shim))
        if paired:
            lo_parts, rgb_parts = [low] * rows, [rgb] * rows
        elif rows > 1:
            lo_parts = low.cons().split([r * sizes[0] for r in range(rows)], tile=memory,
                                      obj_types=[types[0]] * rows)
            rgb_parts = rgb.cons().split([r * sizes[1] for r in range(rows)], tile=memory,
                                       obj_types=[types[1]] * rows)
        else:
            lo_parts, rgb_parts = [low], [rgb]
        if rows > 1:
            matte_parts = matte.prod().join([r * sizes[2] for r in range(rows)], tile=memory,
                                          obj_types=[types[2]] * rows)
        else:
            matte_parts = [matte]
        for row, (lo, color, mask) in enumerate(zip(lo_parts, rgb_parts, matte_parts)):
            core = Tile(column, 2 + row)
            suffix = f"{column}_{row}"
            coeff = Buffer(initial_value=weights, tile=core, name=f"weights_{suffix}")
            scratch = Buffer(types[4], tile=core, name=f"upsampled_patch_{suffix}")
            workers.append(Worker(work, [lo.cons(), color.cons(), mask.prod(), coeff, scratch,
                                         right if paired and row == 1 else fn],
                                  tile=core, name=f"tail_{suffix}", stack_size=8192))

    def sequence(packed, output, *ports):
        group = TaskGroup()
        tile_rows = HEIGHT // (OH * columns)
        band = WIDTH // OW
        for col, (feature, color, matte) in enumerate(zip(*[ports[i:i + columns]
                                                           for i in (0, columns, 2 * columns)])):
            y = col * tile_rows * OH
            low_stride = LO_FRAME[1] * LO_CHANNELS
            color_stride = RGB_FRAME[1] * RGB_CHANNELS
            matte.drain(output, TensorAccessPattern((1, HEIGHT * WIDTH), y * WIDTH,
                        [tile_rows, band, OH, OW], [OH * WIDTH, OW, WIDTH, 1]),
                        group=group, wait=True)
            pair_factor = 2 if paired else 1
            feature.fill(packed, TensorAccessPattern((1, LO_SIZE + RGB_SIZE), y // 2 * low_stride,
                         [tile_rows, band // pair_factor, LO_H, low_width * LO_CHANNELS],
                         [OH // 2 * low_stride, pair_factor * OW // 2 * LO_CHANNELS, low_stride, 1]), group=group)
            color.fill(packed, TensorAccessPattern((1, LO_SIZE + RGB_SIZE), LO_SIZE + y * color_stride,
                       [tile_rows, band // pair_factor, IH, rgb_width * RGB_CHANNELS],
                       [OH * color_stride, pair_factor * OW * RGB_CHANNELS, color_stride, 1]), group=group)
        group.finish()

    runtime = Runtime(sequence, [source, alpha, *feature_ports, *color_ports, *matte_ports])
    return Program(iron.get_current_device(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, choices=[4, 8], default=8)
    parser.add_argument("--rows", type=int, choices=[1, 2], default=1)
    parser.add_argument("--depth", type=int, choices=[1, 2], default=2)
    parser.add_argument("--variant", choices=["", "-patch", "-bfp", "-ring", "-ring-bfp", "-dual-ring-bfp", "-paired-dual-ring-bfp", "-paired-dual-ring-bfp-logits",
                   "-paired-dual-ring-bfp-packed", "-paired-dual-ring-bfp-lanes"], default="")
    args = parser.parse_args()
    if "paired" in args.variant and args.rows != 2:
        parser.error("paired DMA requires two workers per column")
    build = HERE / (f"tail-c{args.columns}d{args.depth}" + (f"r{args.rows}" if args.rows > 1 else "") + args.variant)
    build.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    compiler = tail.specialize(source=tensor(LO_SIZE + RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
                               columns=args.columns, depth=args.depth, variant=args.variant, rows=args.rows)
    images = map(Path, compiler.compile())
    image, = (p for p in images if p.suffix == ".xclbin")
    for name in ("final.xclbin", "insts.bin", "input_with_addresses.mlir"):
        shutil.copy2(image.with_name(name), build / name)
    manifest = {"image": str(build / "final.xclbin"), "inst": str(build / "insts.bin"),
                "gather": True, "tail": True}
    (build / "image.json").write_text(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    main()
