"""Convert the dequantized float32 encoder to Core ML for the Apple Neural Engine.

The one Min node is not in onnxsim's Core ML op list, and the path it sits on is integer
arithmetic, so this lowers Min(x, c) to Where(Less(x, c), x, c) before export. Core ML
then places each layer on the CPU, GPU or ANE; unsupported layers fall back, and phase 4
measures the score shift.

Usage: .venv/bin/python convert.py
"""
from pathlib import Path

import onnx
import onnxsim
from onnx import helper
from onnxsim import export_coreml

SRC = Path("bundle/model/encoder-fp32.onnx")
OUT_DIR = Path("bundle/model-ane")

model = onnx.load(str(SRC))
for node in model.graph.node:
    if node.op_type != "Min":
        continue
    x, c = node.input
    out = node.output[0]
    less = helper.make_node("Less", [x, c], [out + "_lt"], name=node.name + "_less")
    where = helper.make_node("Where", [out + "_lt", x, c], [out], name=node.name + "_where")
    node.op_type = "Identity"
    del node.input[:]
    node.input.extend([x])
    node.output[:] = [out + "_unused"]
    idx = next(i for i, n in enumerate(model.graph.node) if n is node)
    for new in (less, where):
        model.graph.node.insert(idx, new)
        idx += 1
    print("lowered Min:", node.name)

model, ok = onnxsim.simplify(model)
if not ok:
    raise SystemExit("simplify failed")
# Static I/O: every window is padded to 512 tokens and the attention mask zeroes the
# padding. The compiled model rejects data-dependent shapes, so the internal Shape/Gather
# chain must fold at compile time.
for inp in model.graph.input:
    dims = inp.type.tensor_type.shape.dim
    for i, d in enumerate(dims):
        d.ClearField("dim_param")
        d.dim_value = 1 if i == 0 else 512
onnx.checker.check_model(model)

mlmodel = export_coreml(
    model,
    convert_to="mlprogram",
    compute_units="CPU_AND_NE",
    skip_model_load=False,
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
mlmodel.save(str(OUT_DIR / "encoder-ane.mlpackage"))
print("saved", OUT_DIR / "encoder-ane.mlpackage")