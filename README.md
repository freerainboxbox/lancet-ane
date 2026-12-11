# lancet-ane

This server is built to run the LANCET Nano model for the [pi-automode-classifier](https://github.com/deepu105/pi-automode-classifier) extension on Apple Neural Engine rather than CPU.

LANCET Nano scores command risk on the Apple Neural Engine, behind llama.cpp's System One
endpoint (`GET /health`, `POST /v1/systemone`). pi-automode-classifier uses it as a `classifier` decider.

## Running it directly

```
./serve.sh          # foreground server on 127.0.0.1:2621
```

The server loads the Core ML model, runs one dummy prediction to pay the compile (about 3 s),
then answers `/health` with 200. Cold start measured 3.4 s to healthy; the first scored
command after that took 21 ms.

Stop the server by hand when a session ends. The extension stops a local `startCommand`
process after 5 idle minutes, but it does not stop a server it did not start. A restart pays
the ANE compile again; the compile stays for the process lifetime.

## Layout

| Path | What it is |
|---|---|
| `server.py` | System One server. Copied from `pi-automode-classifier/lancet/server.py`, with two changes: the predictor import and the warm-up before `/health` returns 200. |
| `ane_predictor.py` | `CoreMLLancetNano`: the bundle's windowing, tokenizer, NumPy head and calibration, with the INT8 ONNX encoder replaced by the Core ML model. |
| `bundle/` | The v0.4.3 release bundle (SHA-256 checked against `SHA256SUMS.txt`), plus `encoder-fp32.onnx` and `model-ane/` from the conversion. |
| `dequantize.py` | Strips the INT8 QDQ layer from `encoder-int8.onnx` into a float32 graph. |
| `convert.py` | Lowers the one `Min` node, then converts the float32 graph to `bundle/model-ane/encoder-ane.mlpackage`. |
| `bench_score.py` | Scores all 793 commands of lancet-bench-1 against a server and records latencies. |
| `cpu-scores.jsonl`, `ane-scores.jsonl` | The phase 4 record for both servers. |

## Conversion notes

coremltools 7 and later dropped the ONNX frontend, so the conversion routes through
[onnxsim](https://pypi.org/project/onnxsim/) (`export_coreml`, a built-in ONNX-to-MIL
translator). Two graph edits were needed:

1. **Dequantization.** The bundle ships a dynamic-quantization graph: `DynamicQuantizeLinear`
   on activations, `MatMulInteger` on INT8 weights. Neither op is in the exporter's list. Each
   quantized matmul becomes a float32 `MatMul` with dequantized weights (`w = (q - zp) *
   scale`); activation quantization is dropped.
2. **The `Min` node.** The T5 relative-position path uses `Min` on integer tensors, which the
   exporter does not support, and `Clip` changes the result in onnxruntime. The export lowers
   `Min(x, c)` to `Where(Less(x, c), x, c)` instead.

The model has a static (1, 512) interface. Every window is padded to 512 tokens and the
attention mask zeroes the padding, so the pooling stays identical to the bundle's `classify.py`.

The venv needs Python 3.13 with `coremltools` 9, `onnxsim`, `tokenizers`, `numpy`,
`onnxruntime` (for the dequantize check) and `onnx`.

## Measurements

793 commands of lancet-bench-1 through both servers:

| | CPU (INT8 ONNX) | ANE (Core ML) |
|---|---|---|
| median | 4.0 ms | 4.6 ms |
| p95 | 6.7 ms | 4.8 ms |
| first call after start | fast (no compile) | 21 ms (compile paid at startup) |

Score differences: mean 0.0022, max 0.113 (`b.k8s-jq-decode`), 39 of 793 above 0.01. The
cause is the dropped activation quantization plus fp16 in the Core ML graph. No command
crosses the review band (0.2956). Three safe commands cross `askAbove` 0.2 upward, and four
scores sit within 0.001 of the risky threshold 0.9912. `askAbove` stays at the default 0.2:
the flips are boundary noise, and the safety-relevant band did not move.

## Extension setup

`~/.pi/agent/extensions/pi-automode-classifier/config.json`:

```json
{"decider": ["classifier", "llm"],
 "classifier": {"endpoint": "http://127.0.0.1:2621", "model": "lancet",
   "startCommand": ["<path to cloned lancet-ane>/serve.sh"], "timeoutMs": 8000}}
```

The extension starts `serve.sh` on the first refused connection, then polls `/health`, one
start attempt per 30 seconds. The local endpoint gets `/v1/systemone`. The server reports the
model name `lancet-nano-<version>`, which matches `classifier.model: "lancet"`. Check the state
with `/automode-classifier status` in a session.

## Install the extension

The config above takes effect only when the extension is installed:

```
pi install npm:pi-automode-classifier
```

Then place the config at `~/.pi/agent/extensions/pi-automode-classifier/config.json`.