"""Run MLFF32x attention and projection directly into the MLFF16x input."""
import argparse
from math import prod
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

from composed_front import make_sections
from composed_mlff16_front import make_mlff16_sections
from depthwise import LOW_SIZE, STEM_RGB_SIZE
from design import HEIGHT, WIDTH, tensor
import mlff4_front
import mlff8_front
import mlff16_front
import mlff8_tail


@iron.jit
def chain(source32: In, source16_front: InOut, upstream16: InOut, source: InOut, upstream: InOut,
          features: InOut, branches: InOut, shared: InOut, alpha: Out, *, keep32: CompileTime[bool]):
    thirtytwo, reduce32 = mlff8_tail.make_configuration(
        source32, source16_front, level=32, variant="carry" if keep32 else "aligned",
        output_shape=mlff16_front.LOW, output_offset=mlff16_front.LOW_OFFSET,
        output_buffer=mlff16_front.SOURCE_SIZE,
    )
    stages, calls = make_mlff16_sections(
        source16_front, upstream16, source, upstream, features,
        keep_summaries=True, share_high=True, pair_high=True, share_dpp=True,
    )
    prepare, sixteen, front, attention = stages
    produce16, reduce16, calculate, reduce8 = calls

    def sequence(source32, source16_front, upstream16, source, upstream, features, branches, shared, alpha):
        with thirtytwo.configure():
            reduce32.call(source32, source16_front)
        with prepare.configure():
            produce16.call(source16_front, source, upstream16)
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

    entry = Runtime(sequence, [source32, source16_front, upstream16, source, upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(features, branches, shared, alpha, entry)
    return Program.compose([thirtytwo, *stages, early, middle, tail], entry=entry,
                           expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-summaries", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        source32=tensor(prod(mlff8_tail.MLFF32_FRAME)), source16_front=tensor(mlff16_front.SOURCE_SIZE),
        upstream16=tensor(prod(mlff8_tail.MLFF16_FRAME)), source=tensor(mlff8_front.SOURCE_SIZE),
        upstream=tensor(mlff8_tail.INPUT_SIZE), features=tensor(mlff4_front.STEM_FEATURE_INPUT),
        branches=tensor(mlff4_front.FRAME_OUT), shared=tensor(LOW_SIZE + STEM_RGB_SIZE),
        alpha=tensor(HEIGHT * WIDTH), keep32=args.keep_summaries, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
