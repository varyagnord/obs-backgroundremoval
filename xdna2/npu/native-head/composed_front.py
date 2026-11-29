"""Run all MLFF4x branches and the final mask in one XDNA dispatch."""
import argparse
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

import coarse_project
import depthwise
import mlff4_front
from depthwise import LOW_SIZE, STEM_RGB_SIZE
from design import HEIGHT, WIDTH, tensor


def make_sections(features, branches, shared, alpha, entry, *, columns=(6, 2),
                  share_stripes=True, keep_high=False, stem_high=True, merge_rgb=True, horizontal=2, stem_input=None, stem_base=0,
                  stem_frame=None, stem_volume=0, project_stem0=False, share_color=False, tail_bands=depthwise.ROWS_PER_STRIPE, wide_head=False, native_head=False, vector="32pad", local_head_input=False, direct_cooked=False, vector_gate=False, native_projection=False, summary_carry=False, coarse_weights=None, front4_weights=None, mlff2_weights=None, preproject_low=False, packed_attention=False, coarse_summary_carry=False, projection_name="program_configuration"):
    early, produce_branches = mlff4_front.make_configuration(features, shared, branches, column_counts=columns,
                                                          share_stripes=share_stripes, keep_high=keep_high, stem_high=stem_high, merge_rgb=merge_rgb, horizontal=horizontal, **(front4_weights or {}))
    if stem_input is None:
        row_mode = "poolvec"
    else:
        row_mode = "preprojected" if project_stem0 else "fast"
    # Keep the next cooked patch ready while the projection tiles consume the first.
    cooked_depth = 2 if summary_carry and preproject_low else 1
    tail, finish = depthwise.make_configuration(
        shared, alpha, explicit=True, cooked_depth=cooked_depth, raw_depth=4, diagnostic="", vector=vector,
        pointwise=True, row_mode=row_mode,
        split=False, consumer_memory=False,
        stem=stem_input is None, reuse_rgb=stem_input is None, stem_input=stem_input,
        stem_base=stem_base, stem_frame=stem_frame, stem_volume=stem_volume, share_color=share_color, bands=tail_bands, wide_head=wide_head, native_head=native_head, local_head_input=local_head_input, direct_cooked=direct_cooked, vector_gate=vector_gate, native_projection=native_projection, summary_carry=summary_carry, preproject_low=preproject_low, **(mlff2_weights or {}),
    )

    middle, project = coarse_project.make_configuration(
        branches, shared, explicit=True, coordinator=entry, depth=1, attention=True, name=projection_name,
        block=8, share_patch=True, native_weights=True, color_between=merge_rgb, preproject_low=preproject_low, packed_attention=packed_attention,
        summary_carry=coarse_summary_carry, **(coarse_weights or {}),
    )
    return early, middle, tail, produce_branches, project, finish


@iron.jit
def chain(features: In, branches: InOut, shared: InOut, alpha: Out,
          *, columns: CompileTime[tuple], share_stripes: CompileTime[bool], keep_high: CompileTime[bool], stem_high: CompileTime[bool], merge_rgb: CompileTime[bool], horizontal: CompileTime[int]):
    def sequence(features, branches, shared, alpha):
        with early.configure():
            produce_branches.call(features, shared, branches)
        with middle.configure():
            project.call(branches, shared)
        with tail.configure():
            finish.call(shared, alpha)

    entry = Runtime(sequence, [features, branches, shared, alpha], name="compose_sequence", implicit_configure=False)
    early, middle, tail, produce_branches, project, finish = make_sections(
        features, branches, shared, alpha, entry, columns=columns, share_stripes=share_stripes,
        keep_high=keep_high, stem_high=stem_high, merge_rgb=merge_rgb, horizontal=horizontal,
    )
    return Program.compose([early, middle, tail], entry=entry, expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, nargs="+")
    parser.add_argument("--share-stripes", action="store_true")
    parser.add_argument("--keep-high", action="store_true")
    parser.add_argument("--stem-high", action="store_true")
    parser.add_argument("--merge-rgb", action="store_true")
    parser.add_argument("--horizontal", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.stem_high and not args.share_stripes:
        parser.error("The native RGB stem uses --share-stripes")
    if args.merge_rgb and not args.stem_high:
        parser.error("Merging RGB consumers requires --stem-high")
    if args.horizontal > 1 and not args.merge_rgb:
        parser.error("Horizontal bands are available for the merged stem")
    columns = args.columns or ((6, 2) if args.merge_rgb else (4, 3, 1))
    set_current_device(from_name("npu2", n_cols=8))
    design = chain.specialize(
        features=tensor(mlff4_front.STEM_FEATURE_INPUT if args.stem_high else mlff4_front.FEATURE_INPUT), branches=tensor(mlff4_front.FRAME_OUT),
        shared=tensor(LOW_SIZE + STEM_RGB_SIZE), alpha=tensor(HEIGHT * WIDTH),
        columns=tuple(columns), share_stripes=args.share_stripes, keep_high=args.keep_high, stem_high=args.stem_high, merge_rgb=args.merge_rgb, horizontal=args.horizontal, full_elf=True, use_cache=False,
    )
    image, _ = design.compile()
    print(Path(image).resolve())


if __name__ == "__main__":
    main()
