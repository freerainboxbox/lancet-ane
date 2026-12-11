"""Remove the INT8 QDQ layer from encoder-int8.onnx and rebuild a float32 graph.

The bundle ships a dynamic-quantization graph: DynamicQuantizeLinear on activations,
MatMulInteger with INT8 weights, and DequantizeLinear on the embedding. Each quantized
matmul becomes a float32 MatMul with dequantized weights (w = (q - zp) * scale).
Activation quantization is dropped; phase 4 measures the score shift against the INT8 path.

Usage: .venv/bin/python dequantize.py
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

SRC = Path("bundle/model/encoder-int8.onnx")
DST = Path("bundle/model/encoder-fp32.onnx")

model = onnx.load(str(SRC))
g = model.graph
initializers = {init.name: init for init in g.initializer}
producers = {out: node for node in g.node for out in node.output}
consumers = {}
for node in g.node:
    for inp in node.input:
        consumers.setdefault(inp, []).append(node)

new_initializers = {}
remove_nodes = []      # DQL, DQ, Cast, Mul (scale chain), MatMulInteger
rewires = {}           # tensor name -> replacement tensor name


def f32_array(name):
    return numpy_helper.to_array(initializers[name])


def dequant_weight(q_name, zp_name, scale_name):
    w = f32_array(q_name).astype(np.float32)
    zp = f32_array(zp_name)
    scale = f32_array(scale_name)
    return (w - zp.astype(np.float32) * np.ones_like(w, dtype=np.float32)) * scale


# 1. Dequantized embeddings: DequantizeLinear(gather_output, weight_scale, weight_zero_point).
for node in list(g.node):
    if node.op_type != "DequantizeLinear":
        continue
    src = producers.get(node.input[0])
    if src is None or src.op_type != "Gather":
        raise SystemExit("unexpected DequantizeLinear source: " + node.name)
    data_name = src.input[0]
    w_fp32 = dequant_weight(data_name, node.input[2], node.input[1])
    deq_name = data_name + "_fp32"
    new_initializers[deq_name] = numpy_helper.from_array(w_fp32, deq_name)
    src.input[0] = deq_name  # gather from the float32 weights
    # The DQ output becomes the gather output; drop the DQ.
    rewires[node.output[0]] = node.input[0]
    remove_nodes.append(node)

# 2. Quantized matmuls: MatMulInteger(a_q, w_q, a_zp, w_zp) -> float32 MatMul(a_fp32, w_fp32).
for node in list(g.node):
    if node.op_type != "MatMulInteger":
        continue
    a_q, w_q, a_zp, w_zp = node.input
    dql = producers.get(a_q)
    if dql is None or dql.op_type != "DynamicQuantizeLinear":
        raise SystemExit("unexpected MatMulInteger activation: " + node.name)
    a_fp32 = dql.input[0]
    # Weight scales sit in the `*_scales_mul` chain that dequantizes the result.
    scale_mul = [c for c in consumers[node.output[0]] if c.op_type == "Cast"]
    if len(scale_mul) != 1:
        raise SystemExit("unexpected MatMulInteger output consumers: " + node.name)
    cast = scale_mul[0]
    scale_nodes = [c for c in consumers[cast.output[0]] if c.op_type == "Mul"]
    if len(scale_nodes) != 1:
        raise SystemExit("unexpected Cast consumers: " + cast.name)
    scale_node = scale_nodes[0]
    # scale_node multiplies the int result by (a_scale * w_scale); find the w_scale initializer
    # in the scales_mul chain.
    scales_mul = producers.get(scale_node.input[1] if scale_node.input[1] != cast.output[0] else scale_node.input[0])
    w_scale_name = next(i for i in scales_mul.input
                        if i not in (dql.output[1],) and i in initializers)
    w_fp32 = dequant_weight(w_q, w_zp, w_scale_name)
    mm_name = node.name.replace("_quant", "") + "_fp32"
    new_initializers[mm_name] = numpy_helper.from_array(w_fp32, mm_name)
    mm = helper.make_node("MatMul", [a_fp32, mm_name], [scale_node.output[0]], name=mm_name)
    g.node.append(mm)  # appended after surgery; ordering does not matter to onnx
    # Everything downstream of the dequantizing Mul now reads the float32 matmul.
    rewires[scale_node.output[0]] = mm.output[0]
    remove_nodes.extend([node, cast, scale_node, scales_mul])
    # The quantizer output and zero point become dead once the DQL nodes go.

# 3. Drop the dynamic quantizers; nothing should still need them.
for node in list(g.node):
    if node.op_type == "DynamicQuantizeLinear":
        remove_nodes.append(node)

remove_names = {id(n) for n in remove_nodes}
keep = [n for n in g.node if id(n) not in remove_names]

# Apply rewires (iteratively, since replacements may point at rewired tensors).
for node in keep:
    for _ in range(10):
        changed = False
        for idx, inp in enumerate(node.input):
            if inp in rewires and rewires[inp] != inp:
                node.input[idx] = rewires[inp]
                inp = rewires[inp]
                changed = True
        if not changed:
            break

del g.node[:]

# Topological sort: the appended float32 matmuls sit at the end of the node list.
# Inputs are graph inputs, initializers, or outputs of earlier nodes.
known = set(g.input[i].name for i in range(len(g.input))) | set(initializers) | set(new_initializers)
ordered, remaining = [], list(keep)
while remaining:
    for n in list(remaining):
        if all((not i) or i in known for i in n.input):
            ordered.append(n)
            known.update(n.output)
            remaining.remove(n)
            break
    else:
        raise SystemExit("cycle in graph")
g.node.extend(ordered)
del g.initializer[:]

# Copy over untouched initializers that are still referenced.
used = {i for n in g.node for i in n.input} | {g.output[0].name}
for name, init in initializers.items():
    if name not in new_initializers and name in used:
        g.initializer.append(init)
g.initializer.extend(new_initializers.values())

# The appended float32 matmuls broke topological order; onnxsim re-sorts and drops dead nodes.
import onnxsim
model, ok = onnxsim.simplify(model)
if not ok:
    raise SystemExit("onnxsim simplify failed")
onnx.checker.check_model(model)
onnx.save(model, str(DST))
print("fp32 graph saved:", DST)

# onnxruntime sanity: run both graphs on one window and compare.
import json
import onnxruntime as ort
from pathlib import Path as P

meta = json.loads((P("bundle/model/model.json")).read_text())
size = meta["input"]["windowTokens"]
x = np.asarray([[1, *np.random.default_rng(0).integers(3, 1000, size - 2), 2]], dtype=np.int64)
feed = {"input_ids": x, "attention_mask": np.ones_like(x)}
out_int8 = ort.InferenceSession(str(SRC), providers=["CPUExecutionProvider"]).run(None, feed)[0]
out_fp32 = ort.InferenceSession(str(DST), providers=["CPUExecutionProvider"]).run(None, feed)[0]
diff = np.abs(out_int8 - out_fp32)
print(f"hidden diff: max={diff.max():.6f} mean={diff.mean():.6f}")