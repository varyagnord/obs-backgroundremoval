"""Drive all MLFF8x branches, attention and the final matte in one dispatch."""
import argparse
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

from composed_front import make_sections
from depthwise import LOW_SIZE, STEM_RGB_SIZE
from design import HEIGHT, WIDTH, tensor
import mlff4_front
import mlff8_front
import mlff8_tail


@iron.jit
def chain(source: In, upstream: InOut, features: InOut, branches: InOut, shared: InOut,
          alpha: Out, *, columns: CompileTime[tuple], keep_high: CompileTime[bool], broadcast_dpp: CompileTime[bool]):
    front, calculate = mlff8_front.make_configuration(source, upstream, columns=columns,
                                                        keep_high=keep_high, broadcast_dpp=broadcast_dpp)
    attention, produce = mlff8_tail.make_configuration(upstream, features, variant="carry")

    def sequence(source, upstream, features, branches, shared, alpha):
        with front.configure():
            calculate.call(source, upstream)
        with attention.configure():
            produce.call(upstream, features)
        with early.configure():
            produce_branches.call(features, shared, branches)
        with middle.configure():
            project.call(branches, shared)
        with tail.configure():
            finish.call(shared, alpha)

    entry = Runtime(sequence, [source, upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(
        features, branches, shared, alpha, entry,
    )
    return Program.compose([front, attention, early, middle, tail], entry=entry,
                           expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, nargs=3, default=(4, 3, 1))
    parser.add_argument("--keep-high", action="store_true")
    parser.add_argument("--broadcast-dpp", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        source=tensor(mlff8_front.SOURCE_SIZE), upstream=tensor(mlff8_tail.INPUT_SIZE),
        features=tensor(mlff4_front.STEM_FEATURE_INPUT), branches=tensor(mlff4_front.FRAME_OUT),
        shared=tensor(LOW_SIZE + STEM_RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
        columns=tuple(args.columns), keep_high=args.keep_high, broadcast_dpp=args.broadcast_dpp, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
