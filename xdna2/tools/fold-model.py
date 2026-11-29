import argparse
from collections import Counter
from pathlib import Path

import onnx
import onnxruntime as ort
from onnxsim import simplify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    original = onnx.load(options.source)
    folded, ok = simplify(original, check_n=2, overwrite_input_shapes={"img": [1, 3, 256, 448]})
    if not ok:
        raise RuntimeError("onnxsim did not validate the constant-folded graph")
    onnx.checker.check_model(folded, full_check=True)
    onnx.save(folded, options.destination)
    for label, model in (("original", original), ("folded", folded)):
        print(label, len(model.graph.node), dict(Counter(node.op_type for node in model.graph.node)))


if __name__ == "__main__":
    main()
