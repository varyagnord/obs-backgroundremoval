"""Capture XDNA 2 tile, L1, MemTile and shim DMA events for one MLFF16x front."""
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
import mlff16_front as native
import mlff8_front
import mlff32_front
from mlff8_tail import MLFF32_FRAME
from mlff8_tail import MLFF16_FRAME

TRACE_SIZE = 262144
KERNEL = "mlff16_front_cfg:mlff16_front"


@iron.jit
def front(source: In, raw8: In, result: Out, *, pair: CompileTime[bool], mode: CompileTime[str]):
    config, entry = native.make_configuration(
        source, raw8, result, share_high=pair, pair_high=pair, share_dpp=pair,
        trace_size=TRACE_SIZE if mode != "off" else 0, trace_dma=mode == "dma")
    return Program.compose([config], entry=entry, expand_load_pdis=True).resolve_program()


@iron.jit
def front32(source: In, raw8: In, result: Out, *, span: CompileTime[int]):
    config, entry = mlff32_front.make_configuration(source, raw8, result, high_multicast=span, trace_size=TRACE_SIZE)
    return Program.compose([config], entry=entry, expand_load_pdis=True).resolve_program()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--mode", choices=("off", "core", "dma"), default="core")
    parser.add_argument("--mlff32-span", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    path = args.destination
    path.mkdir(exist_ok=True)
    set_current_device(from_name("npu2", n_cols=8))
    stage32 = args.mlff32_span is not None
    frame_layout = MLFF32_FRAME if stage32 else MLFF16_FRAME
    size = prod(mlff32_front.HIGH) if stage32 else native.SOURCE_SIZE
    parameters = dict(source=tensor(size), raw8=tensor(mlff8_front.SOURCE_SIZE),
                      result=tensor(prod(frame_layout)), use_cache=False)
    if stage32:
        if args.mode == "off":
            parser.error("MLFF32x capture requires tracing")
        design = front32.specialize(**parameters, span=args.mlff32_span)
    else:
        design = front.specialize(**parameters, pair=args.pair, mode=args.mode)
    image_path, instructions = design.compile()
    mlir = Path(image_path).parent / "input_with_addresses.mlir"

    device = pyxrt.device(0)
    image = pyxrt.xclbin(str(image_path))
    device.register_xclbin(image)
    context = pyxrt.hw_context(device, image.get_uuid())
    entry, = image.get_kernels()
    kernel = pyxrt.kernel(context, entry.get_name())
    runner = pyxrt.run(kernel)
    code_data = Path(instructions).read_bytes()
    code = XrtTransport(device, len(code_data), pyxrt.bo.cacheable, kernel.group_id(1))
    code.host_bytes[:] = np.frombuffer(code_data, dtype=np.uint8)
    code.to_device(0, code.nbytes)
    runner.set_arg(0, 3)
    runner.set_arg(1, code.handle(0, code.nbytes))
    runner.set_arg(2, len(code_data))
    source, raw8, output, capture = [
        XrtTransport(device, size, pyxrt.bo.host_only, 0)
        for size in (size * 2, mlff8_front.SOURCE_SIZE * 2, prod(frame_layout) * 2, TRACE_SIZE)
    ]
    params = (source, raw8, output) if args.mode == "off" else (source, raw8, output, capture)
    for i, bo in enumerate(params, 3):
        runner.set_arg(i, bo.handle(0, bo.nbytes))

    source.host_bytes.fill(0)
    source_values = source.host_bytes.view(ml_dtypes.bfloat16)
    if stage32:
        chunks = ((256, 32, 56), (512, 16, 28), (1024, 8, 14), (256, 4, 7))
        file = "mlff32-front-input.f32"
    else:
        chunks = ((256, 32, 56), (512, 16, 28), (128, 8, 14), (256, 4, 7))
        file = "mlff16-front-input.f32"
    sizes = list(map(prod, chunks))
    frame = np.fromfile(file, dtype=np.float32, count=sum(sizes))
    _, high, low, dpp = [value.reshape(shape).transpose(1, 2, 0)
                        for value, shape in zip(np.split(frame, np.cumsum(sizes[:-1])), chunks)]
    if stage32:
        source_values.reshape(mlff32_front.HIGH)[:] = low
    else:
        source_values[:native.LOW_OFFSET].reshape(native.HIGH)[1:-1, 1:-1] = high
        source_values[native.LOW_OFFSET:].reshape(native.LOW)[1:-1, 1:-1] = low
    raw8.host_bytes.fill(0)
    raw8.host_bytes.view(ml_dtypes.bfloat16)[mlff8_front.OFFSETS[2]:].reshape(mlff8_front.DPP)[:] = dpp
    for bo in (source, raw8, output, capture):
        if bo in (output, capture):
            bo.host_bytes.fill(0)
        bo.to_device(0, bo.nbytes)

    runner.start()
    state = runner.wait(2500)
    if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f"Trace dispatch did not complete, state {state}")
    for bo in (output, capture):
        bo.from_device(0, bo.nbytes)
    branches = output.host_bytes.view(ml_dtypes.bfloat16).reshape(frame_layout)[3:-3, 3:-3, :-8]
    branches.transpose(2, 0, 1).astype(np.float32).tofile(path / "branches.f32")
    if args.mode == "off":
        return
    raw = capture.host_bytes.view(np.uint32)
    if not raw.any() or raw[-1]:
        raise ValueError("Empty or potentially truncated AIE capture")
    trace = TraceConfig(TRACE_SIZE, trace_file=str(path / "raw.txt"))
    trace.write_trace(raw)
    decoded = trace.trace_to_json(str(mlir), str(path / "events.json"), kernel="mlff32_front_cfg:mlff32_front" if stage32 else KERNEL)
    events = [e for filename in decoded for e in json.loads(Path(filename).read_text())]
    markers = [e for e in events if e.get("ph") == "B" and e.get("name") in ("INSTR_EVENT_0", "INSTR_EVENT_1")]
    pairs = 16 if stage32 else 14
    if len(markers) != 2 * pairs:
        raise ValueError(f"Expected {pairs} kernel pairs, captured {len(markers)} marker events")
    cycles = []
    for begin, end in zip(markers[::2], markers[1::2]):
        if begin["name"] != "INSTR_EVENT_0" or end["name"] != "INSTR_EVENT_1" or end["ts"] <= begin["ts"]:
            raise ValueError("Invalid kernel marker pair")
        cycles.append(end["ts"] - begin["ts"])
    result = {"image": str(image_path), "mlir": str(mlir), "kernel_cycles": cycles,
              "sum_kernel_cycles": sum(cycles), "last_end_minus_first_start": markers[-1]["ts"] - markers[0]["ts"],
              "events": dict(Counter(e.get("name") for e in events if e.get("ph") == "B"))}
    (path / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
