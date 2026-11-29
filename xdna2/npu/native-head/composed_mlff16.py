"""Produce the MLFF16x projection directly in the MLFF8x input layout."""
import argparse
from math import prod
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
def chain(upstream16: In, source: InOut, upstream: InOut, features: InOut,
          branches: InOut, shared: InOut, alpha: Out, *, keep_summaries: CompileTime[bool]):
    sixteen, reduce16 = mlff8_tail.make_configuration(
        upstream16, source, level=16, variant="carry" if keep_summaries else "aligned",
        output_shape=mlff8_front.LOW,
        output_offset=mlff8_front.OFFSETS[1], output_buffer=mlff8_front.SOURCE_SIZE,
    )
    front, calculate = mlff8_front.make_configuration(source, upstream, keep_high=True, broadcast_dpp=True)
    attention, reduce8 = mlff8_tail.make_configuration(upstream, features, variant="carry")

    def sequence(upstream16, source, upstream, features, branches, shared, alpha):
        with sixteen.configure():
            reduce16.call(upstream16, source)
        with front.configure():
            calculate.call(source, upstream)
        with attention.configure():
            reduce8.call(upstream, features)
        with early.configure():
            produce_branches.call(features, shared, branches)
        with middle.configure():
            project.call(branches, shared)
        with tail.configure():
            finish.call(shared, alpha)

    entry = Runtime(sequence, [upstream16, source, upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(features, branches, shared, alpha, entry)
    return Program.compose([sixteen, front, attention, early, middle, tail], entry=entry,
                           expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-summaries", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        upstream16=tensor(prod(mlff8_tail.MLFF16_FRAME)),
        source=tensor(mlff8_front.SOURCE_SIZE), upstream=tensor(mlff8_tail.INPUT_SIZE),
        features=tensor(mlff4_front.STEM_FEATURE_INPUT), branches=tensor(mlff4_front.FRAME_OUT),
        shared=tensor(LOW_SIZE + STEM_RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
        keep_summaries=args.keep_summaries, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
