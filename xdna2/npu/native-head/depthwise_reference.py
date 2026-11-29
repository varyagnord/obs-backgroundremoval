"""FP32 fixtures for the fused MLFF2x depthwise-to-alpha boundary."""
import argparse
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument("--rgb", default="../quality.f32")
parser.add_argument("--label", default="depthwise")
args = parser.parse_args()
model = "../mean-only.onnx"
names = ["/mlff2x/Resize_output_0", "/mlff2x/Resize_1_output_0", "/mlff2x/Resize_2_output_0"]
settings = ort.SessionOptions()
settings.intra_op_num_threads = 4
settings.inter_op_num_threads = 1
settings.add_session_config_entry("session.intra_op.allow_spinning", "0")


def session(tag, inputs, outputs):
    path = f"{args.label}-{tag}.onnx"
    onnx.utils.extract_model(model, path, inputs, outputs)
    return ort.InferenceSession(path, settings, providers=["CPUExecutionProvider"]), path


colors = np.memmap(args.rgb, dtype=np.float32, mode="r").reshape(-1, 1, 3, 256, 448)
producer, _ = session("producer", ["img"], names)
with open(f"{args.label}-input.f32", "wb") as out:
    for color in colors:
        for values in producer.run(names, {"img": color}):
            values.tofile(out)

fixture = np.memmap(f"{args.label}-input.f32", dtype=np.float32, mode="r").reshape(-1, 1, 67, 128, 224)
model_tail, path = session("tail-reference", [*names, "img"], ["alpha"])
limits = (0, 32, 64, 67)
feeds = [{**{name: hidden[:, limits[i]:limits[i + 1]] for i, name in enumerate(names)}, "img": rgb}
         for hidden, rgb in zip(fixture, colors)]
with open(f"{args.label}-tail-reference.f32", "wb") as out:
    for feed in feeds:
        model_tail.run(None, feed)[0].tofile(out)

times = []
for index in range(180):
    start = perf_counter_ns()
    model_tail.run(None, feeds[index % len(feeds)])
    times.append((perf_counter_ns() - start) / 1e6)
print(json.dumps({"frames": len(feeds), "nodes": len(onnx.load(path).graph.node),
                  "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
                  "max_ms": max(times)}))
