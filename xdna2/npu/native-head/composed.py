"""Execute both native PP-MattingV2 configurations in one XDNA dispatch."""
import argparse
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, InOut, Out, Program, Runtime
from aie.iron.device import from_name
from aie.utils import set_current_device

import coarse_project
import depthwise
from depthwise import LOW_SIZE, STEM_RGB_SIZE
from design import HEIGHT, WIDTH, tensor


@iron.jit
def chain(source: In, shared: InOut, alpha: Out, *, mode: CompileTime[str],
          packed_mac: CompileTime[bool], attention: CompileTime[bool], block: CompileTime[int],
          share_patch: CompileTime[bool], two_workers: CompileTime[bool],
          native_weights: CompileTime[bool], cycles: CompileTime[bool]):
    consumer, consume = depthwise.make_configuration(
        shared, alpha, explicit=True, cooked_depth=1, raw_depth=4, diagnostic="",
        vector="32pad", pointwise=True, row_mode="poolvec", split=False,
        consumer_memory=False, stem=True, reuse_rgb=True,
    )

    def sequence(source, shared, alpha):
        with producer.configure():
            produce.call(source, shared)
        with consumer.configure():
            consume.call(shared, alpha)

    entry = Runtime(sequence, [source, shared, alpha], name="compose_sequence", implicit_configure=False)
    producer, produce = coarse_project.make_configuration(
        source, shared, explicit=True, coordinator=entry, depth=1, packed_mac=packed_mac,
        attention=attention, block=block, share_patch=share_patch, two_workers=two_workers,
        native_weights=native_weights, cycles=cycles,
    )
    return Program.compose([producer, consumer], entry=entry,
                           expand_load_pdis=True if mode.startswith("expand") else None,
                           reconfig_teardown=True if mode == "expand-teardown" else None).resolve_program()


def specialize(mode, packed_mac=False, attention=False, block=8, share_patch=False,
               two_workers=False, native_weights=False, cycles=False):
    set_current_device(from_name("npu2", n_cols=8))
    return chain.specialize(
        source=tensor(coarse_project.patch_elements(attention)), shared=tensor(LOW_SIZE + STEM_RGB_SIZE),
        alpha=tensor(HEIGHT * WIDTH), mode=mode, packed_mac=packed_mac, attention=attention,
        block=block, share_patch=share_patch, two_workers=two_workers, native_weights=native_weights,
        cycles=cycles, full_elf=True, use_cache=False,
        aiecc_flags=["--load-pdi-to-ctrl-pkt"] if mode == "control-packets" else [],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["load-pdi", "expand", "expand-teardown", "control-packets"], default="load-pdi")
    parser.add_argument("--packed-mac", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--block", type=int, choices=[4, 8])
    parser.add_argument("--share-patch", action="store_true")
    parser.add_argument("--two-workers", action="store_true")
    parser.add_argument("--native-weights", action="store_true")
    parser.add_argument("--cycles", action="store_true")
    args = parser.parse_args()
    if (args.block is not None or args.share_patch or args.two_workers) and not args.attention:
        parser.error("Window variations require the attention stage")
    if args.attention and args.packed_mac:
        parser.error("Use the baseline projection kernel for attention")
    block = args.block or 8
    if args.native_weights and (not args.attention or args.two_workers or block != 8):
        parser.error("Native weight panels are available for the four-worker, eight-pixel attention stage")
    if args.cycles and not args.native_weights:
        parser.error("Per-core cycles are available for the native-weight kernel")
    two_workers = args.attention and not args.native_weights
    design = specialize(args.mode, args.packed_mac, args.attention, block, args.share_patch,
                        two_workers, args.native_weights, args.cycles)
    for name in design.compile():
        if name is not None:
            print(Path(name).resolve())


if __name__ == "__main__":
    main()
