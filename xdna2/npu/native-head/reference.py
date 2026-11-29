"""Capture held-out producer features without changing the original weights."""
import sys

import numpy as np
import onnx
import onnxruntime as ort

low = "--low" in sys.argv
feature = "/mlff2x/conv_out/Relu_output_0" if low else "/Concat_2_output_0"
stem = "low" if low else "features"
onnx.utils.extract_model("../mean-only.onnx", f"{stem}-producer.onnx", ["img"], [feature])
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
frames = np.memmap("../quality.f32", mode="r", dtype=np.float32).reshape(-1, 1, 3, 256, 448)
producer = ort.InferenceSession(f"{stem}-producer.onnx", opts, providers=["CPUExecutionProvider"])
with open(f"{stem}.f32", "wb") as out:
    for frame in frames:
        producer.run(None, {"img": frame})[0].tofile(out)
