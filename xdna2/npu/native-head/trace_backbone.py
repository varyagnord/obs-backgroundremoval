"""Profile one 512-input, 8-output-channel STDC convolution slice."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.iron import Buffer, CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.device import Tile, from_name
from aie.iron.controlflow import range_
from aie.utils import set_current_device
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEventAIE2P as Core
import ml_dtypes
import numpy as np
import pyxrt

import backbone
from design import HERE, tensor
from run_coarse import Command

CAPACITY = 65536
REPEATS = 16


def selected(stream):
    stage = next(s for s in backbone.TAIL if s.key == "7/conv_list.1/conv/Conv")
    return replace(stage, block=7, stream_rows=True) if stream else stage


def compute(ins, outs, kernel, weight, partial, stream):
    for _ in range_(REPEATS):
        dst = outs.acquire(1)
        for row in range(3 if stream else 1):
            data = ins.acquire(1)
            if stream:
                kernel(data, dst, weight, partial, row)
            else:
                kernel(data, dst, weight)
            ins.release(1)
        outs.release(1)


@iron.jit
def run(source: In, target: Out, *, stream: CompileTime[bool], prefetch: CompileTime[bool]):
    stage = selected(stream)
    pack, _ = backbone.load_weights()
    weights = pack[f"{stage.key}_0"]
    take, place = (stage.block + 2) * 512, stage.block * 8
    tile = Tile(0, 2)
    input_fifo = ObjectFifo(tensor(take if stream else 3 * take), depth=2 if prefetch else 1, name="conv_input")
    output_fifo = ObjectFifo(tensor(place), depth=1, name="conv_output")
    signature = [tensor(take if stream else 3 * take), tensor(place), tensor(len(weights))]
    if stream:
        signature.extend((np.ndarray[(64,), np.dtype[np.float32]], np.int32))
    kernel = Kernel(stage.symbol, str(HERE / (stage.symbol + "_trace.o")), signature)
    params = Buffer(initial_value=weights, tile=tile, name="conv_weights")
    partial = Buffer(np.ndarray[(64,), np.dtype[np.float32]], tile=tile, name="partial") if stream else None
    worker = Worker(compute, [input_fifo.cons(), output_fifo.prod(), kernel, params, partial, stream],
                    tile=tile, stack_size=2048)

    def sequence(src, dst, in_port, out_port):
        group = TaskGroup()
        out_port.drain(dst, group=group, wait=True)
        in_port.fill(src, group=group)
        group.finish()

    shim = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
    runtime = Runtime(sequence, [source, target, input_fifo.prod(tile=shim), output_fifo.cons(tile=shim)])
    program = Program(iron.get_current_device(), runtime, workers=[worker])
    program.enable_trace(trace_size=CAPACITY, workers=[worker],
                         coretile_events=[Core.INSTR_EVENT_0, Core.INSTR_EVENT_1, Core.MEMORY_STALL,
                                          Core.LOCK_STALL, Core.STREAM_STALL],
                         egress_shim_col=1)
    return program.resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    args = parser.parse_args()
    if args.prefetch and not args.stream:
        parser.error("--prefetch requires --stream")
    out = args.output
    out.mkdir(exist_ok=True)
    block = selected(args.stream).block
    set_current_device(from_name("npu2", n_cols=2))
    design = run.specialize(source=tensor(REPEATS * 3 * (block + 2) * 512), target=tensor(REPEATS * block * 8),
                            stream=args.stream, prefetch=args.prefetch, use_cache=False)
    image, instructions = map(Path, design.compile())
    manifest = out / "image.json"
    manifest.write_text(json.dumps({"image": str(image), "inst": str(instructions)}) + "\n")
    device = pyxrt.device(0)
    cmd = Command(device, manifest)
    source, target, trace = [
        XrtTransport(device, n, pyxrt.bo.host_only, cmd.kernel.group_id(i))
        for i, n in enumerate((REPEATS * 6 * (block + 2) * 512, REPEATS * 2 * block * 8, CAPACITY), 3)
    ]
    sample = np.fromfile("smoke-rgb-backbone.f32", np.float32, count=1024*8*14).reshape(1024, 8, 14)
    data = np.pad(sample[:512].transpose(1, 2, 0), ((1, 1), (1, 1), (0, 0)))
    source.host_bytes.view(ml_dtypes.bfloat16)[:] = np.tile(data[:3, :block + 2].ravel(), REPEATS)
    target.host_bytes.fill(0)
    trace.host_bytes.fill(0)
    for bo in (source, target, trace):
        bo.to_device(0, bo.nbytes)
    cmd.bind(source, target)
    cmd.runner.set_arg(5, trace.handle(0, trace.nbytes))
    cmd.execute()
    for bo in (target, trace):
        bo.from_device(0, bo.nbytes)
    target.host_bytes.view(ml_dtypes.bfloat16)[:block*8].astype(np.float32).tofile(out / "slice.f32")
    data = trace.host_bytes.view(np.uint32)
    if not data.any() or data[-1]:
        raise ValueError("Empty or potentially truncated trace")
    profile = TraceConfig(CAPACITY, trace_file=str(out / "raw.txt"))
    profile.write_trace(data)
    layout = image.parent / "input_with_addresses.mlir"
    decoded = profile.trace_to_json(str(layout), str(out / "events.json"), kernel="main:sequence")
    markers = [e for p in decoded for e in json.loads(Path(p).read_text())
               if e.get("ph") == "B" and e.get("name") in ("INSTR_EVENT_0", "INSTR_EVENT_1")]
    intervals = 3 if args.stream else 1
    captured = len(markers) // (2 * intervals)
    complete = markers[:captured * 2 * intervals]
    expected = ["INSTR_EVENT_0", "INSTR_EVENT_1"] * (captured * intervals)
    if captured < 8 or [m["name"] for m in complete] != expected:
        raise ValueError(f"Expected at least 8 complete samples, captured {len(markers)} marker events")
    cycles = [b["ts"] - a["ts"] for a, b in zip(complete[::2], complete[1::2])]
    gaps = [next_row["ts"] - prev_row["ts"]
            for prev_row, next_row in zip(complete[1:-1:2], complete[2::2])]
    result = {"pixels": block, "median_gap_cycles": float(np.median(gaps)), "captured_repetitions": captured, "attempted_repetitions": REPEATS,
              "cycles": cycles, "cycles_per_pixel": sum(cycles) / (captured * block)}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
