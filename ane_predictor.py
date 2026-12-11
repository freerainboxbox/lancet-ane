"""LANCET Nano predictor that scores with the Core ML encoder on the Apple Neural Engine.

Same interface the bundle's classify.LancetNano exposes to server.py: .meta, .tokenizer and
.score(command, shell). The INT8 ONNX encoder is replaced by the converted Core ML model in
bundle/model-ane; the tokenizer (Hugging Face tokenizers), the windowing, the NumPy head and
the calibration stay exactly as the bundle ships them, so only the encoder numerics change.

Every window is padded to a fixed 512 tokens; the attention mask zeroes the padding and the
owned-token mask keeps the pooling identical to classify.py.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from coremltools.models import MLModel
from tokenizers import ByteLevelBPETokenizer

SHELLS = ("bash", "powershell", "cmd")
# export.json hashes the ONNX encoder, which the Core ML build replaces. Hash-check the rest.
FILES = ("head.npz", "vocab.json", "merges.txt", "model.json")


def windows(payload, size=512, overlap=64, bos=1, eos=2):
    """Overlapping windows; `owned` marks each payload token exactly once. Copied from classify.py."""
    capacity = size - 2
    if not payload or not 0 <= overlap < capacity:
        raise ValueError("Empty input or invalid window contract")
    result, start, previous_end = [], 0, 0
    while start < len(payload):
        end = min(len(payload), start + capacity)
        owned = [int(start + i >= previous_end) for i in range(end - start)]
        result.append(([bos, *payload[start:end], eos], [0, *owned, 0]))
        if end == len(payload):
            break
        previous_end, start = end, end - overlap
    if sum(sum(mask) for _, mask in result) != len(payload):
        raise ValueError("Every token must be pooled exactly once")
    return result


class CoreMLLancetNano:
    def __init__(self, directory):
        self.directory = Path(directory)
        export = json.loads((self.directory / "export.json").read_text(encoding="utf-8"))
        if not export.get("validationComplete"):
            raise ValueError("Incomplete export")
        for name in FILES:
            if hashlib.sha256((self.directory / name).read_bytes()).hexdigest() != export["sha256"][name]:
                raise ValueError("Artifact hash mismatch: " + name)
        self.meta = json.loads((self.directory / "model.json").read_text(encoding="utf-8"))
        if self.meta.get("format") != "semantic-windowed-1":
            raise ValueError("Unsupported model format: " + str(self.meta.get("format")))
        self.tokenizer = ByteLevelBPETokenizer(str(self.directory / "vocab.json"), str(self.directory / "merges.txt"))
        head = np.load(self.directory / "head.npz")
        self.projection = head["projection"].astype(np.float64)
        self.norm_weight, self.norm_bias = head["norm_weight"].astype(np.float64), head["norm_bias"].astype(np.float64)
        self.norm_eps = float(head["norm_eps"])
        self.head_weight, self.head_bias = head["head_weight"].astype(np.float64), head["head_bias"].astype(np.float64)
        contract = self.meta["input"]
        self.window_tokens, self.overlap, self.max_bytes = contract["windowTokens"], contract["overlapTokens"], contract["maxUtf8Bytes"]
        self.session = MLModel(str(self.directory / "encoder-ane.mlpackage"))

    def reject(self, command, shell):
        if shell not in SHELLS:
            return "unsupported-shell"
        if not isinstance(command, str):
            return "command-not-string"
        if not command.strip():
            return "empty-command"
        if "\0" in command:
            return "nul-byte"
        try:
            size = len(command.encode("utf-8"))
        except UnicodeEncodeError:
            return "invalid-unicode"
        if size > self.max_bytes:
            return "raw-input-too-long"
        return None

    def _encode_window(self, window_ids):
        """One Core ML call. Pads to the model's fixed 512-token shape; the mask zeroes the padding."""
        size = 512
        ids = np.asarray([window_ids], dtype=np.int32)
        mask = np.ones_like(ids)
        if ids.shape[1] < size:
            pad = np.zeros((1, size - ids.shape[1]), dtype=np.int32)
            ids = np.concatenate([ids, pad], axis=1)
            mask = np.concatenate([mask, pad], axis=1)
        out = self.session.predict({"input_ids": ids, "attention_mask": mask})
        # Drop the padding rows before returning; the owned mask indexes the real tokens.
        return np.asarray(out["hidden"], dtype=np.float64)[0][:len(window_ids)]

    def logits(self, command):
        """[risk, ask] logits; the ask logit is a diagnostic and never sets the band."""
        ids = self.tokenizer.encode(command).ids
        total = np.zeros(self.projection.shape[0])
        maximum = np.full(self.projection.shape[0], -np.inf)
        count = 0
        for window_ids, owned in windows(ids, self.window_tokens, self.overlap):
            hidden = self._encode_window(window_ids)
            mask = np.asarray(owned, dtype=bool)
            total += hidden[mask].sum(0)
            maximum = np.maximum(maximum, hidden[mask].max(0))
            count += int(mask.sum())
        z = self.projection @ np.concatenate([total / count, maximum])
        z = (z - z.mean()) / math.sqrt(z.var() + self.norm_eps) * self.norm_weight + self.norm_bias
        out = self.head_weight @ z + self.head_bias
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite-model-output")
        return out

    def score(self, command, shell="bash"):
        result = {"score": None, "classification": "review", "reason": self.reject(command, shell),
                  "reviewThreshold": self.meta["reviewThreshold"], "riskyThreshold": self.meta["riskyThreshold"],
                  "experimental": True, "executionAuthorized": False}
        if result["reason"]:
            return result
        try:
            risk, _ = self.logits(command)
        except FloatingPointError:
            return {**result, "reason": "nonfinite-model-output"}
        cal = self.meta["calibration"]
        z = cal["scale"] * risk + cal["bias"]
        score = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        band = ("risky" if risk >= self.meta["riskyLogitThreshold"] else
                "review" if risk >= self.meta["reviewLogitThreshold"] else "not_flagged")
        return {**result, "score": score, "classification": band, "riskLogit": float(risk),
                "reason": "uncertainty-band" if band == "review" else None}