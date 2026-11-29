"""Check the tail projection on hardware and measure attention and matrix cycles."""
import argparse
import json
from pathlib import Path

import aie.iron as iron
from aie.dialects.aie import AIETileType
from aie.iron import Buffer, CompileTime, In, Kernel, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.utils import set_current_device
from aie.utils.hostruntime.xrtruntime.tensor import XrtTransport
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEventAIE2P as Event
import ml_dtypes
import numpy as np
import pyxrt

from depthwise import ATTENTION_CARRY, COOK_PATCH, COOK_ROWS, COOK_WIDTH, PROJECTION_CACHE_WORDS, VERTICAL_CARRY
from design import HERE, OW, tensor
from ingress import PATCHES_PER_STRIPE
from projection import (FEATURE_CHANNELS, PART_ELEMENTS, PROJECT_ROWS, TAIL_ATTENTION_WORDS, attention_parameters,
                        packed_tail_attention_weights, packed_tail_weights, projection_parameters)
from run_coarse import Command

CAPACITY = 262144
REPEATS = 12
BANDS = 4
STRIPE_PATCHES = BANDS * PATCHES_PER_STRIPE
MARKERS = ("INSTR_EVENT_0", "INSTR_EVENT_1")


@iron.jit
def project(source: In, result: Out, *, native: CompileTime[bool], current_gate: CompileTime[bool],
            carry: CompileTime[bool], vertical: CompileTime[bool], repeats: CompileTime[int],
            kernel_object: CompileTime[str], attention_weights: CompileTime[str]):
    compute = Tile(0, 2)
    parameters = Tile(0, 3)
    shims = Tile(0, 0, tile_type=AIETileType.ShimNOCTile)
    incoming = ObjectFifo(tensor(COOK_PATCH), depth=1, name="mlff2_trace_input")
    outgoing = ObjectFifo(tensor(PART_ELEMENTS), depth=1, name="mlff2_trace_output")
    if attention_weights:
        attention = np.fromfile(attention_weights, dtype="<u2")
        if attention.size not in (TAIL_ATTENTION_WORDS, 2 * 10 * 64):
            raise ValueError("Unexpected size of trace attention weights")
    elif carry and not kernel_object:
        attention = packed_tail_attention_weights()
    else:
        attention = attention_parameters()
    initial = (*(packed_tail_weights() if native else projection_parameters()), attention)
    weights = [Buffer(initial_value=data, tile=parameters, name=f"mlff2_trace_coefficients_{i}")
               for i, data in enumerate(initial)]
    scheme = "native-cached" if carry else "native-vector" if current_gate else "native" if native else "static"
    symbol = "ppmatting_project_attention_pair_cached" if carry else "ppmatting_project_attention"
    signature = [tensor(COOK_PATCH), tensor(PART_ELEMENTS), *(tensor(len(data)) for data in initial)]
    if carry:
        signature.extend((tensor(ATTENTION_CARRY), np.int32, np.int32))
    if vertical:
        symbol = "ppmatting_project_attention_vertical"
        signature.extend((tensor(VERTICAL_CARRY), np.int32, tensor(PROJECTION_CACHE_WORDS)))
    run = Kernel(symbol, kernel_object or str(HERE / f"projection-attention-{scheme}-trace.o"), signature)
    saved = Buffer(tensor(ATTENTION_CARRY), tile=compute, name="mlff2_trace_summary") if carry else None
    saved_rows = Buffer(tensor(VERTICAL_CARRY), tile=compute, name="mlff2_trace_rows") if vertical else None

    panel_cache = (Buffer(tensor(PROJECTION_CACHE_WORDS), tile=parameters, name="mlff2_trace_panels")
                   if vertical else None)

    def worker(input_port, output_port, kernel, saved, saved_rows, panel_cache, *coefficients):
        from aie.dialects import arith
        from aie.ir import IntegerType

        for index in range_(repeats):
            features = input_port.acquire(1)
            output = output_port.acquire(1)
            if saved is None:
                kernel(features, output, *coefficients)
            else:
                ty = IntegerType.get_signless(32)
                position = arith.index_cast(ty, index)
                width = arith.constant(ty, PATCHES_PER_STRIPE)
                patch = arith.remui(position, width)
                part = arith.constant(ty, 0)
                if saved_rows is None:
                    kernel(features, output, *coefficients, saved, patch, part)
                else:
                    stripe_position = arith.remui(position, arith.constant(ty, STRIPE_PATCHES))
                    previous_band = arith.extui(ty, arith.cmpi(arith.CmpIPredicate.uge, stripe_position, width))
                    kernel(features, output, *coefficients, saved, patch, part, saved_rows, previous_band, panel_cache)
            input_port.release(1)
            output_port.release(1)

    def sequence(src, dest, input_port, output_port):
        tasks = TaskGroup()
        output_port.drain(dest, group=tasks, wait=True)
        input_port.fill(src, group=tasks)
        tasks.finish()

    runtime = Runtime(sequence, [source, result, incoming.prod(tile=shims), outgoing.cons(tile=shims)])
    tile = Worker(worker, [incoming.cons(), outgoing.prod(), run, saved, saved_rows, panel_cache, *weights], tile=compute, stack_size=6400)
    program = Program(iron.get_current_device(), runtime, workers=[tile])
    program.enable_trace(trace_size=CAPACITY, workers=[tile],
                         coretile_events=[Event.INSTR_EVENT_0, Event.INSTR_EVENT_1],
                         egress_shim_col=1)
    return program.resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--current-gate", action="store_true")
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--stripes", action="store_true", help="use two inputs with four bands each")
    parser.add_argument("--vertical", action="store_true", help="reuse summaries between bands")
    parser.add_argument("--kernel-object", type=Path)
    parser.add_argument("--attention-weights", type=Path)
    args = parser.parse_args()
    if args.attention_weights and not args.kernel_object:
        parser.error("--attention-weights requires a matching --kernel-object")
    carry = args.carry or args.vertical
    stripes = args.stripes or args.vertical
    repeats = 2 * STRIPE_PATCHES if stripes else REPEATS
    args.output.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=2))
    design = project.specialize(source=tensor(COOK_PATCH * repeats), result=tensor(PART_ELEMENTS * repeats),
                                native=args.native or args.current_gate or carry,
                                current_gate=args.current_gate or carry, carry=carry, vertical=args.vertical, repeats=repeats,
                                kernel_object=str(args.kernel_object.resolve(strict=True)) if args.kernel_object else "",
                                attention_weights=str(args.attention_weights.resolve(strict=True)) if args.attention_weights else "",
                                use_cache=False)
    image, instructions = map(Path, design.compile())
    manifest = args.output / "image.json"
    manifest.write_text(json.dumps({"image": str(image), "inst": str(instructions)}) + "\n")
    device = pyxrt.device(0)
    command = Command(device, manifest)
    source, result, trace = [
        XrtTransport(device, length, pyxrt.bo.host_only, command.kernel.group_id(i))
        for i, length in enumerate((2 * COOK_PATCH * repeats, 2 * PART_ELEMENTS * repeats, CAPACITY), 3)
    ]
    random = np.random.default_rng(25)
    features = np.zeros((repeats, COOK_ROWS, COOK_WIDTH, FEATURE_CHANNELS), dtype=np.float32)
    if stripes:
        width = COOK_WIDTH + (PATCHES_PER_STRIPE - 1) * OW
        height = COOK_ROWS + (BANDS - 1) * PROJECT_ROWS
        for start in range(0, repeats, STRIPE_PATCHES):
            stripe = np.zeros((height, width, FEATURE_CHANNELS), dtype=np.float32)
            stripe[..., :67] = random.uniform(-1, 1, (*stripe.shape[:-1], 67))
            stripe[..., 67] = 1
            stripe[:2] = stripe[:, :2] = 0
            for band in range(BANDS):
                y = band * PROJECT_ROWS
                for patch in range(PATCHES_PER_STRIPE):
                    x = patch * OW
                    features[start + band * PATCHES_PER_STRIPE + patch] = stripe[y:y + COOK_ROWS, x:x + COOK_WIDTH]
    elif args.current_gate or carry:
        width = COOK_WIDTH + (PATCHES_PER_STRIPE - 1) * OW
        for begin in range(0, repeats, PATCHES_PER_STRIPE):
            stripe = np.zeros((COOK_ROWS, width, FEATURE_CHANNELS), dtype=np.float32)
            stripe[..., :67] = random.uniform(-1, 1, (*stripe.shape[:-1], 67))
            stripe[..., 67] = 1
            stripe[:2] = stripe[:, :2] = 0
            for index in range(min(repeats - begin, PATCHES_PER_STRIPE)):
                features[begin + index] = stripe[:, index * OW:index * OW + COOK_WIDTH]
    else:
        features[..., :67] = random.uniform(0, 1, (*features.shape[:-1], 67))
        features[..., 67] = 1
    source.host_bytes.view(ml_dtypes.bfloat16)[:] = features.ravel()
    for bo in (result, trace):
        bo.host_bytes.fill(0)
    for bo in (source, result, trace):
        bo.to_device(0, bo.nbytes)
    command.bind(source, result)
    command.runner.set_arg(5, trace.handle(0, trace.nbytes))
    command.execute()
    for bo in (result, trace):
        bo.from_device(0, bo.nbytes)
    result.host_bytes.tofile(args.output / "projected.bf16")
    data = trace.host_bytes.view(np.uint32)
    if not data.any() or data[-1]:
        raise ValueError("Expected a non-empty and untruncated MLFF2 trace")
    profile = TraceConfig(CAPACITY, trace_file=str(args.output / "raw.txt"))
    profile.write_trace(data)
    layout = image.parent / "input_with_addresses.mlir"
    paths = profile.trace_to_json(str(layout), str(args.output / "events.json"), kernel="main:sequence")
    events = [event for path in paths for event in json.loads(Path(path).read_text())
              if event.get("ph") == "B" and event.get("name") in MARKERS]
    captured = len(events) // 4
    if captured < 8 or captured > repeats or [e["name"] for e in events[:captured * 4]] != list(MARKERS) * (captured * 2):
        raise ValueError(f"Expected paired markers, captured {len(events)} marker events")
    stamps = np.asarray([event["ts"] for event in events[:captured * 4]]).reshape(-1, 4)
    stats = {"repeats": captured,
             "attention_cycles": (stamps[:, 1] - stamps[:, 0]).tolist(),
             "projection_cycles": (stamps[:, 3] - stamps[:, 2]).tolist()}
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
