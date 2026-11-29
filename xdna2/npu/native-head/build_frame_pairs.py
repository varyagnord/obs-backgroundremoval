"""Build an XDNA2 image with one-, two- and optionally three-frame XRT entries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from frame_pair_weights import (
    SHARED_SINGLE_ENTRY, SHARED_TRIPLET_ENTRY, add_shared_single_entry, add_triplet_entry, split_pair_weights,
)


def prepare_ir(source, scripts, work):
    initial = work / "pair-initial.mlir"
    pair = work / "pair.mlir"
    dual = work / "aie.mlir"
    for script, arguments in (
        ("compose.py", (source, initial)),
        ("complete-shim.py", (initial, pair)),
        ("dual-entry.py", (source, pair, dual)),
    ):
        subprocess.run([sys.executable, scripts / script, *arguments], check=True)
    return dual


def compact_configuration(export, pair_entry, single_entry="compose_sequence", triplets=False):
    original = json.loads((export / "full_elf_config.json").read_text())
    selected, = (kernel for kernel in original["xrt-kernels"] if kernel["name"] == "program_configuration")
    pdis = {"empty_0.pdi", "empty_1.pdi", "program_configuration.pdi"}
    selected["PDIs"] = [entry for entry in selected["PDIs"] if Path(entry["PDI_file"]).name in pdis]
    if {Path(entry["PDI_file"]).name for entry in selected["PDIs"]} != pdis:
        raise ValueError("The paired runtime is missing a configuration image")
    for entry in selected["PDIs"]:
        entry["PDI_file"] = str(export / Path(entry["PDI_file"]).name)

    names = {single_entry, pair_entry, "aiecc_empty"}
    instances = selected["instance"]
    selected["instance"] = [entry for entry in instances if entry["id"] in names]
    if triplets:
        names.add(SHARED_TRIPLET_ENTRY)
        selected["instance"].extend(entry for entry in instances if entry["id"] == SHARED_TRIPLET_ENTRY)
    if {entry["id"] for entry in selected["instance"]} != names:
        raise ValueError("The paired runtime is missing an XRT entry")
    for entry in selected["instance"]:
        entry["TXN_ctrl_code_file"] = str(export / f"npu_insts_full_elf_program_configuration_{entry['id']}.bin")
    return {"xrt-kernels": [selected]}


def build(source, scripts, weights, output, shared_single=False, triplets=False):
    compiler = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "bin/aiecc"
    peano = os.environ["PEANO_INSTALL_DIR"]
    with TemporaryDirectory(prefix="frame-pairs-", dir=output.parent) as temporary:
        work = Path(temporary)
        source_ir = prepare_ir(source, scripts, work)
        weight_bytes = weights.stat().st_size
        if weight_bytes % 2:
            raise ValueError("The weight payload must contain complete BF16 words")
        rewritten, pair_entry = split_pair_weights(source_ir.read_text(), weight_bytes // 2)
        single_entry = "compose_sequence"
        if shared_single or triplets:
            rewritten = add_shared_single_entry(rewritten, weight_bytes // 2)
            single_entry = SHARED_SINGLE_ENTRY
        if triplets:
            rewritten = add_triplet_entry(rewritten, weight_bytes // 2)
        source_ir.write_text(rewritten)
        export = work / "export"
        export.mkdir()
        subprocess.run([
            compiler, source_ir, f"--output-dir={export}", f"--tmpdir={work / 'aiecc'}", f"--peano={peano}",
            "--get=npu_insts_full_elf_{0}.bin", "--get-full-elf", "--get-pdi", "--get=full_elf_config.json",
            "--expand-load-pdis", "--device-name=program_configuration",
        ], check=True)
        manifest = work / "full_elf_config.json"
        manifest.write_text(json.dumps(compact_configuration(export, pair_entry, single_entry, triplets), indent=2) + "\n")
        image = work / output.name
        subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", manifest, "-o", image], check=True)
        image.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scripts", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared-single", action="store_true")
    parser.add_argument("--triplets", action="store_true")
    args = parser.parse_args()
    build(args.source.resolve(), args.scripts.resolve(), args.weights.resolve(), args.output.resolve(),
          args.shared_single, args.triplets)


if __name__ == "__main__":
    main()
