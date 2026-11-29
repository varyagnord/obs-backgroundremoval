"""Measure one 36-token DPP attention head with hardware event markers."""
import argparse
from collections import Counter
import json
from pathlib import Path

import aie.iron as iron
from aie.iron import CompileTime, InOut, Program
from aie.iron.device import from_name
from aie.utils import set_current_device
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
from aie.utils.trace import TraceConfig
import ml_dtypes
import numpy as np
import pyxrt

from design import tensor
import dpp_attention
import dpp_mlp
from dpp_tail import CHANNELS, GRIDS
from run_coarse import Command

CAPACITY = 262144
ENTRY = "dpp_attention_cfg:dpp_attention"


@iron.jit
def calculate(data: InOut, *, matrix: CompileTime[bool], vector_softmax: CompileTime[bool]):
    configuration, entry = dpp_attention.make_configuration(data, matrix=matrix, trace_size=CAPACITY, vector_softmax=vector_softmax)
    return Program.compose([configuration], entry=entry, expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--vector-softmax", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    design = calculate.specialize(data=tensor(dpp_attention.SOURCE_SIZE), matrix=args.matrix, vector_softmax=args.vector_softmax, use_cache=False)
    image, instructions = map(Path, design.compile())
    manifest = args.output / "image.json"
    manifest.write_text(json.dumps({"image": str(image), "inst": str(instructions)}) + "\n")

    device = pyxrt.device(0)
    xrt = Command(device, manifest)
    data = XrtTransport(device, 2 * dpp_attention.SOURCE_SIZE, pyxrt.bo.host_only, xrt.kernel.group_id(3))
    trace = XrtTransport(device, CAPACITY, pyxrt.bo.host_only, xrt.kernel.group_id(4))
    for bo in (data, trace):
        bo.host_bytes.fill(0)
    values = data.host_bytes.view(ml_dtypes.bfloat16)
    parts = [CHANNELS * g * g for g in GRIDS]
    pooled = np.fromfile("dpp-pool-adaptive.f32", np.float32, count=sum(parts))
    for g, offset, local in zip(GRIDS, dpp_attention.POOLED, np.split(pooled, np.cumsum(parts[:-1]))):
        values[offset:offset + local.size].reshape(g * g, CHANNELS)[:] = local.reshape(CHANNELS, g * g).T
    for bo in (data, trace):
        bo.to_device(0, bo.nbytes)
    arguments = (3, xrt.code.handle(0, xrt.code.nbytes), xrt.code.nbytes,
                 data.handle(0, data.nbytes), trace.handle(0, trace.nbytes))
    for i, arg in enumerate(arguments):
        xrt.runner.set_arg(i, arg)
    xrt.execute()
    for bo in (data, trace):
        bo.from_device(0, bo.nbytes)

    start = dpp_mlp.BRANCH_RESIDUAL[0]
    result = values[start:start + parts[0]].reshape(36, CHANNELS).T.ravel().astype(np.float32)
    result.tofile(args.output / "attention.f32")
    raw = trace.host_bytes.view(np.uint32)
    if not raw.any() or raw[-1]:
        raise ValueError("Empty or potentially truncated AIE trace")
    profile = TraceConfig(CAPACITY, trace_file=str(args.output / "raw.txt"))
    profile.write_trace(raw)
    layout = image.parent / "input_with_addresses.mlir"
    decoded = profile.trace_to_json(str(layout), str(args.output / "events.json"), kernel=ENTRY)
    events = [e for p in decoded for e in json.loads(Path(p).read_text()) if e.get("ph") == "B"]
    markers = [e for e in events if e.get("name") in ("INSTR_EVENT_0", "INSTR_EVENT_1")]
    if [m["name"] for m in markers] != ["INSTR_EVENT_0", "INSTR_EVENT_1"] or markers[1]["ts"] <= markers[0]["ts"]:
        raise ValueError("Expected one complete attention trace interval")
    report = {"cycles": markers[1]["ts"] - markers[0]["ts"], "head_tokens": 36,
              "events": dict(Counter(e["name"] for e in events))}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
