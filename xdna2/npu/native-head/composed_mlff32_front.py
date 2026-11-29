"""Run all of MLFF32x and subsequent decoder stages in one command."""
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
import mlff32_front
import mlff8_tail


def make_mlff32_sections(raw32, source32, source16_front, upstream16, source, upstream, features, *,
                         attention32, high_multicast, high_padded=False, shared_stem=False,
                         tail_weights=None, front_weights=None, packed_attention=False, **weight_dma):
    tail_weights = tail_weights or {}
    frame32 = mlff8_tail.MLFF32_ALIGNED_FRAME if attention32 == "wide" else mlff8_tail.MLFF32_FRAME
    front32, produce32 = mlff32_front.make_configuration(raw32, source, source32,
                                                         high_multicast=high_multicast, output_frame=frame32,
                                                         high_padded=high_padded, **weight_dma)
    thirtytwo, reduce32 = mlff8_tail.make_configuration(
        source32, source16_front, level=32, variant=attention32,
        output_shape=mlff16_front.LOW, output_offset=mlff16_front.LOW_OFFSET,
        output_buffer=mlff16_front.SOURCE_SIZE, packed_attention=packed_attention and attention32 == "wide",
        **tail_weights.get(32, {}),
    )
    stages, calls = make_mlff16_sections(
        source16_front, upstream16, source, upstream, features,
        keep_summaries=True, share_high=True, pair_high=True, share_dpp=True, shared_stem=shared_stem,
        tail_weights=tail_weights, front_weights=front_weights, packed_attention=packed_attention,
    )
    return (front32, thirtytwo, *stages), (produce32, reduce32, *calls)


@iron.jit
def chain(raw32: In, source32: InOut, source16_front: InOut, upstream16: InOut, source: InOut, upstream: InOut,
          features: InOut, branches: InOut, shared: InOut, alpha: Out, *, attention32: CompileTime[str], high_multicast: CompileTime[int]):
    configs, calls = make_mlff32_sections(
        raw32, source32, source16_front, upstream16, source, upstream, features,
        attention32=attention32, high_multicast=high_multicast,
    )
    front32, thirtytwo, *stages = configs
    produce32, reduce32, *calls = calls
    prepare, sixteen, front, attention = stages
    produce16, reduce16, calculate, reduce8 = calls

    def sequence(raw32, source32, source16_front, upstream16, source, upstream, features, branches, shared, alpha):
        with front32.configure():
            produce32.call(raw32, source, source32)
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

    entry = Runtime(sequence, [raw32, source32, source16_front, upstream16, source, upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(features, branches, shared, alpha, entry)
    return Program.compose([front32, thirtytwo, *stages, early, middle, tail], entry=entry,
                           expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-summaries", action="store_true")
    parser.add_argument("--multicast-columns", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--wide-attention", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=8))
    frame32 = mlff8_tail.MLFF32_ALIGNED_FRAME if args.wide_attention else mlff8_tail.MLFF32_FRAME
    design = chain.specialize(
        raw32=tensor(prod(mlff32_front.HIGH)),
        source32=tensor(prod(frame32)), source16_front=tensor(mlff16_front.SOURCE_SIZE),
        upstream16=tensor(prod(mlff8_tail.MLFF16_FRAME)), source=tensor(mlff8_front.SOURCE_SIZE),
        upstream=tensor(mlff8_tail.INPUT_SIZE), features=tensor(mlff4_front.STEM_FEATURE_INPUT),
        branches=tensor(mlff4_front.FRAME_OUT), shared=tensor(LOW_SIZE + STEM_RGB_SIZE),
        alpha=tensor(HEIGHT * WIDTH), attention32="wide" if args.wide_attention else "carry" if args.keep_summaries else "aligned",
         high_multicast=args.multicast_columns, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
