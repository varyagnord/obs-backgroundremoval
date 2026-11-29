"""Chain the MLFF8x SRAM pipeline with the remainder of PP-MattingV2."""
import argparse
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

import mlff4_front
import mlff8_tail
from composed_front import make_sections
from depthwise import LOW_SIZE, STEM_RGB_SIZE
from design import HEIGHT, WIDTH, tensor


@iron.jit
def chain(upstream: In, features: InOut, branches: InOut, shared: InOut, alpha: Out, *, attention: CompileTime[bool], probe: CompileTime[bool], variant: CompileTime[str]):
    previous, produce = mlff8_tail.make_configuration(upstream, features, attention=attention, probe=probe, variant=variant)

    def sequence(upstream, features, branches, shared, alpha):
        with previous.configure():
            produce.call(upstream, features)
        with early.configure():
            produce_branches.call(features, shared, branches)
        with middle.configure():
            project.call(branches, shared)
        with tail.configure():
            finish.call(shared, alpha)

    entry = Runtime(sequence, [upstream, features, branches, shared, alpha],
                    name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(
        features, branches, shared, alpha, entry,
    )
    return Program.compose([previous, early, middle, tail], entry=entry, expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--projection-only", action="store_true")
    parser.add_argument("--probe-gates", action="store_true")
    parser.add_argument("--variant", choices=["aligned", "shifted", "pair", "combined", "timed", "carry"], default="aligned")
    args = parser.parse_args()
    if args.probe_gates and (args.projection_only or args.variant not in ("aligned", "shifted")):
        parser.error("Gate diagnostics require attention and the aligned or shifted kernels")
    if args.projection_only and args.variant == "carry":
        parser.error("Summary reuse requires attention")
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        upstream=tensor(mlff8_tail.INPUT_SIZE), features=tensor(mlff4_front.STEM_FEATURE_INPUT),
        branches=tensor(mlff4_front.FRAME_OUT), shared=tensor(LOW_SIZE + STEM_RGB_SIZE),
        alpha=tensor(HEIGHT * WIDTH), attention=not args.projection_only, probe=args.probe_gates, variant=args.variant, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
