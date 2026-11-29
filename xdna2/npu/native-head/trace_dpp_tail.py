"""Measure device cycles and DMA events for DPP interpolation and residual fusion."""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, In, Out, Program
from aie.iron.device import from_name
from aie.utils import set_current_device
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
from aie.utils.trace import TraceConfig
import ml_dtypes
import numpy as np
import pyxrt

from design import tensor
import dpp_tail
import mlff8_front
from run_coarse import Command

TRACE_SIZE = 131072
KERNEL = "dpp_tail_cfg:dpp_tail"


@iron.jit
def tail(source: In, output: Out, *, compact: CompileTime[bool], fixed: CompileTime[bool]):
    config, entry = dpp_tail.make_configuration(source, output, trace_size=TRACE_SIZE, compact=compact, fixed=fixed)
    return Program.compose([config], entry=entry, expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    dest = args.directory
    dest.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    design = tail.specialize(source=tensor(dpp_tail.SOURCE_SIZE), output=tensor(mlff8_front.SOURCE_SIZE),
                             compact=args.compact or args.fixed, fixed=args.fixed, use_cache=False)
    image, inst = map(Path, design.compile())
    manifest = dest / "image.json"
    manifest.write_text(json.dumps({"image": str(image), "inst": str(inst)}) + "\n")
    device = pyxrt.device(0)
    cmd = Command(device, manifest)
    source, output, trace_bo = [
        XrtTransport(device, n, pyxrt.bo.host_only, cmd.kernel.group_id(i))
        for i, n in enumerate((2 * dpp_tail.SOURCE_SIZE, 2 * mlff8_front.SOURCE_SIZE, TRACE_SIZE), 3)
    ]
    shapes = ((256, 32, 56), (512, 16, 28), (1024, 8, 14), (256, 4, 7),
              *((256, g, g) for g in dpp_tail.GRIDS))
    sizes = list(map(prod, shapes))
    frame = np.fromfile("dpp-tail-input.f32", dtype=np.float32, count=sum(sizes))
    chunks = np.split(frame, np.cumsum(sizes[:-1]))
    packed = np.concatenate([chunk.reshape(shape).transpose(1, 2, 0).ravel()
                             for chunk, shape in zip(chunks[3:], shapes[3:])])
    source.host_bytes.view(ml_dtypes.bfloat16)[:] = packed
    for bo in (output, trace_bo):
        bo.host_bytes.fill(0)
        bo.to_device(0, bo.nbytes)
    source.to_device(0, source.nbytes)
    cmd.bind(source, output)
    cmd.runner.set_arg(5, trace_bo.handle(0, trace_bo.nbytes))
    cmd.execute()
    output.from_device(0, output.nbytes)
    trace_bo.from_device(0, trace_bo.nbytes)
    output.host_bytes.view(ml_dtypes.bfloat16)[mlff8_front.OFFSETS[2]:].reshape(mlff8_front.DPP
                 ).transpose(2, 0, 1).astype(np.float32).tofile(dest / "dpp.f32")

    raw = trace_bo.host_bytes.view(np.uint32)
    if not raw.any() or raw[-1]:
        raise ValueError("Empty or potentially truncated AIE capture")
    trace = TraceConfig(TRACE_SIZE, trace_file=str(dest / "raw.txt"))
    trace.write_trace(raw)
    mlir = image.parent / "input_with_addresses.mlir"
    decoded = trace.trace_to_json(str(mlir), str(dest / "events.json"), kernel=KERNEL)
    events = [e for p in decoded for e in json.loads(Path(p).read_text()) if e.get("ph") == "B"]
    markers = [e for e in events if e.get("name") in ("INSTR_EVENT_0", "INSTR_EVENT_1")]
    if [m["name"] for m in markers] != ["INSTR_EVENT_0", "INSTR_EVENT_1"] or markers[1]["ts"] <= markers[0]["ts"]:
        raise ValueError("Expected one complete device marker pair")
    report = {"image": str(image), "mlir": str(mlir), "kernel_cycles": markers[1]["ts"] - markers[0]["ts"],
              "tap_count": len(dpp_tail.samples(args.compact or args.fixed)[0]),
              "events": dict(Counter(e["name"] for e in events))}
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
