"""Capture the two feature scales and pooled RGB before the fused MLFF2x graph."""
import argparse
import json
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--rgb", default="../quality.f32")
ap.add_argument("--label", default="mlff2x")
ap.add_argument("--native-pool", action="store_true")
args = ap.parse_args()
names = ["/backbone/features.0/relu/Relu_output_0", "/mlff4x/conv_out/Relu_output_0", "/AveragePool_1_output_0"]
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")


def extract(tag, inputs, outputs):
    path = f"{args.label}-{tag}.onnx"
    onnx.utils.extract_model("../mean-only.onnx", path, inputs, outputs)
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"]), path


rgb = np.memmap(args.rgb, mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
producer, _ = extract("producer", ["img"], names)
hi = f"{args.label}-high-input.f32"
lo = f"{args.label}-low-input.f32"
with open(hi, "wb") as high, open(lo, "wb") as low:
    for image in rgb:
        backbone, coarse, color = producer.run(names, {"img": image})
        backbone.tofile(high)
        color.tofile(high)
        coarse.tofile(low)

fine = np.memmap(hi, mode="r", dtype=np.float32).reshape(-1, 1, 35, 128, 224)
coarse = np.memmap(lo, mode="r", dtype=np.float32).reshape(-1, 1, 32, 64, 112)
feed = [{names[0]: a[:, :32], names[1]: b, names[2]: a[:, 32:], "img": r}
        for a, b, r in zip(fine, coarse, rgb)]
if args.native_pool:
    for frame in feed:
        del frame[names[2]]
    selected = names[:2]
else:
    selected = names
tail, path = extract("tail-reference", [*selected, "img"], ["alpha"])
with open(f"{args.label}-tail-reference.f32", "wb") as out:
    for frame in feed:
        tail.run(None, frame)[0].tofile(out)
elapsed = []
for index in range(180):
    start = perf_counter_ns()
    tail.run(None, feed[index % len(feed)])
    elapsed.append((perf_counter_ns() - start) / 1e6)
print(json.dumps({"frames": len(feed), "nodes": len(onnx.load(path).graph.node),
                  "p50_ms": float(np.percentile(elapsed, 50)), "p95_ms": float(np.percentile(elapsed, 95)),
                  "max_ms": max(elapsed)}))
