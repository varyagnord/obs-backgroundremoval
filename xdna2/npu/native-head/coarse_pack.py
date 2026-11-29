"""Prepare static MLFF4x weight panels using native BFP16 EBS8 conversion on AIE."""
import argparse
from math import ceil

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.iron import CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
import numpy as np

from coarse_project import mlff2_low_coefficients, packed_source_digest, parameters
from design import HERE, tensor
from mlff4_geometry import C

SIZE_IN = 2 * (9 * (C // 8) + 1) * 64
PANELS = 2 * 9 * (C // 8)
SIZE_OUT = ceil((128 * 2 + (PANELS + 2) * 72) / 32) * 16


def panel_sizes(panels):
    return 128 + panels * 64, ceil((128 * 2 + (panels + 2) * 72) / 32) * 16


@iron.jit
def pack(source: In, destination: Out, *, panels: CompileTime[int] = PANELS,
         object_file: CompileTime[str] = "coarse_pack.o"):
    size_in, size_out = panel_sizes(panels)
    shim = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
    core = Tile(0, 2)
    feed = ObjectFifo(tensor(size_in), depth=1, name="pack_src")
    receive = ObjectFifo(tensor(size_out), depth=1, name="pack_dst")
    apply = Kernel("ppmatting_pack_bfp", str(HERE / object_file), [tensor(size_in), tensor(size_out)])

    def worker(read, write, kernel):
        src = read.acquire(1)
        dst = write.acquire(1)
        kernel(src, dst)
        read.release(1)
        write.release(1)

    def sequence(src, dst, in_port, out_port):
        group = TaskGroup()
        out_port.drain(dst, group=group, wait=True)
        in_port.fill(src, group=group)
        group.finish()

    runtime = Runtime(sequence, [source, destination, feed.prod(tile=shim), receive.cons(tile=shim)])
    tile = Worker(worker, [feed.cons(), receive.prod(), apply], tile=core, stack_size=2048)
    return Program(iron.get_current_device(), runtime, workers=[tile]).resolve_program()


def pack_mlff2(output, coefficients):
    bias = coefficients[:, -64:].ravel()
    # The BF16 matrix multiplier transposes each weight tile before BFP16 conversion.
    matrices = coefficients[:, :-64].reshape(4, 4, 8, 8).transpose(1, 0, 3, 2).reshape(16, 64)
    size_in, size_out = panel_sizes(len(matrices))
    design = pack.specialize(source=tensor(size_in), destination=tensor(size_out),
                             panels=len(matrices), object_file="mlff2-low-pack.o")
    source = np.concatenate((bias[:128], matrices.ravel()))
    result = iron.zeros(size_out, dtype=np.uint16, device="npu")
    design(iron.tensor(source, device="npu"), result)
    result.to("cpu")
    words = result.numpy()
    np.testing.assert_array_equal(words[:128], bias[:128])
    panels = words[128:128 + (len(matrices) + 2) * 36]
    if not panels.any():
        raise ValueError("Native packer produced empty MLFF2 pointwise panels")
    words = np.concatenate((bias, panels))
    words = np.pad(words, (0, -len(words) % 64)).astype("<u2")
    np.savez(output, panels=words, source_sha256=packed_source_digest([coefficients]))


def pack_mlff2_low(output):
    pack_mlff2(output, mlff2_low_coefficients())


def pack_mlff4(output):
    design = pack.specialize(source=tensor(SIZE_IN), destination=tensor(SIZE_OUT))
    coeff = parameters(True)
    low = []
    for index in (0, 2):
        a, b = coeff[index:index + 2]
        weights = np.stack((a[:-64].reshape(-1, 64), b[:-64].reshape(-1, 64)), axis=1)
        source = iron.tensor(np.concatenate((a[-64:], b[-64:], weights.ravel())), device="npu")
        target = iron.zeros(SIZE_OUT, dtype=np.uint16, device="npu")
        design(source, target)
        target.to("cpu")
        values = target.numpy().copy()
        np.testing.assert_array_equal(values[:128], source.data[:128])
        if not np.any(values[128:128 + PANELS * 36]):
            raise ValueError("Native packer produced an empty weight stream")
        low.append(values)
    np.savez(output, left=low[0], right=low[1], source_sha256=packed_source_digest(coeff))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mlff2-low", action="store_true")
    mode.add_argument("--mlff2-high", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=1))
    if args.mlff2_low:
        pack_mlff2_low(args.output or "mlff2-low-bfp.npz")
    elif args.mlff2_high:
        from depthwise import mlff2_high_coefficients
        pack_mlff2(args.output or "mlff2-high-bfp.npz", mlff2_high_coefficients())
    else:
        pack_mlff4(args.output or "coarse-weights-bfp.npz")


if __name__ == "__main__":
    main()
