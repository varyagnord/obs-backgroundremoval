"""Compose the full MLFF16x decoder cut and following matte stages."""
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
import mlff16_front
import mlff8_front
import mlff8_tail


def make_mlff16_sections(source16_front, upstream16, source, upstream, features, *,
                         keep_summaries, share_high, pair_high, share_dpp, shared_stem=False,
                         tail_weights=None, front_weights=None, packed_attention=False):
    tail_weights = tail_weights or {}
    front_weights = front_weights or {}
    prepare, produce16 = mlff16_front.make_configuration(source16_front, source, upstream16,
                                                        share_high=share_high, pair_high=pair_high,
                                                        share_dpp=share_dpp, **front_weights.get(16, {}))
    sixteen, reduce16 = mlff8_tail.make_configuration(
        upstream16, source, level=16, variant="carry" if keep_summaries else "aligned",
        output_shape=mlff8_front.LOW,
        output_offset=mlff8_front.OFFSETS[1], output_buffer=mlff8_front.SOURCE_SIZE,
        packed_attention=packed_attention and keep_summaries, **tail_weights.get(16, {}),
    )
    front, calculate = mlff8_front.make_configuration(
        source, upstream, keep_high=True, broadcast_dpp=True, **front_weights.get(8, {}),
    )
    if shared_stem:
        attention, reduce8 = mlff8_tail.make_configuration(
            upstream, features, variant="carry", output_shape=mlff4_front.LOW,
            output_offset=mlff4_front.LOW_OFFSET, output_buffer=mlff4_front.FEATURE_INPUT,
            packed_attention=packed_attention, **tail_weights.get(8, {}),
        )
    else:
        attention, reduce8 = mlff8_tail.make_configuration(
            upstream, features, variant="carry", packed_attention=packed_attention, **tail_weights.get(8, {}),
        )

    return (prepare, sixteen, front, attention), (produce16, reduce16, calculate, reduce8)


@iron.jit
def chain(source16_front: In, upstream16: InOut, source: InOut, upstream: InOut, features: InOut,
          branches: InOut, shared: InOut, alpha: Out, *, keep_summaries: CompileTime[bool],
          share_high: CompileTime[bool], pair_high: CompileTime[bool],
          share_dpp: CompileTime[bool]):
    configs, calls = make_mlff16_sections(
        source16_front, upstream16, source, upstream, features,
        keep_summaries=keep_summaries, share_high=share_high, pair_high=pair_high, share_dpp=share_dpp,
    )
    prepare, sixteen, front, attention = configs
    produce16, reduce16, calculate, reduce8 = calls

    def sequence(source16_front, upstream16, source, upstream, features, branches, shared, alpha):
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

    entry = Runtime(sequence, [source16_front, upstream16, source, upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(features, branches, shared, alpha, entry)
    return Program.compose([prepare, sixteen, front, attention, early, middle, tail], entry=entry,
                           expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-summaries", action="store_true")
    parser.add_argument("--share-high", action="store_true")
    parser.add_argument("--pair-high", action="store_true")
    parser.add_argument("--share-dpp", action="store_true")
    args = parser.parse_args()
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        source16_front=tensor(mlff16_front.SOURCE_SIZE),
        upstream16=tensor(prod(mlff8_tail.MLFF16_FRAME)),
        source=tensor(mlff8_front.SOURCE_SIZE), upstream=tensor(mlff8_tail.INPUT_SIZE),
        features=tensor(mlff4_front.STEM_FEATURE_INPUT), branches=tensor(mlff4_front.FRAME_OUT),
        shared=tensor(LOW_SIZE + STEM_RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
        keep_summaries=args.keep_summaries, share_high=args.share_high, pair_high=args.pair_high,
        share_dpp=args.share_dpp, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
