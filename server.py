"""LANCET Nano behind llama.cpp's System One endpoint, scoring on the Apple Neural Engine.

For pi-automode-classifier's classifier decider.

GET /health answers 200 once the model is loaded and one dummy prediction has run, so the first
real request never pays the Core ML compile. POST /v1/systemone takes {"state": {"command": ...},
"questions": {"risky": ...}} and answers {"answers": {"risky": {"type": "noul", "noul": <score>}}}, where the score
is LANCET's calibrated risk from 0 to 1. LANCET reads only the command, so the question text is not used, and it
answers only the one question. Scoring is LANCET's own code with the INT8 ONNX encoder replaced by the converted
Core ML model: CoreMLLancetNano from ane_predictor.py.

Usage: python -I server.py --model <bundle>/model-ane [--host 127.0.0.1] [--port 8080]
"""
import argparse
import json
import signal
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MAX_BODY = 1 << 20


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the Core ML model directory (bundle/model-ane)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=4, help="accepted for compatibility; Core ML picks its own threads")
    args = parser.parse_args()
    # ane_predictor.py sits next to server.py in this repository.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ane_predictor import CoreMLLancetNano

    predictor = CoreMLLancetNano(args.model)
    # One dummy prediction before /health answers 200: the first Core ML prediction compiles the
    # graph and can take seconds, and the extension's classifier.timeoutMs is 5000.
    predictor.score("echo warmup", "bash")
    meta = predictor.meta
    name = f"lancet-nano-{meta['version']}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def fail(self, status, message):
            self.reply(status, {"error": {"message": message}})

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok", "model": name})
            self.fail(404, "not found")

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/systemone":
                return self.fail(404, "not found")
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                return self.fail(413, "request too large")
            try:
                request = json.loads(self.rfile.read(size))
                questions = request["questions"]
                command = request["state"]["command"]
            except (ValueError, KeyError, TypeError):
                return self.fail(400, 'expected {"state": {"command": ...}, "questions": {...}}')
            if list(questions) != ["risky"] or questions["risky"].get("type") not in ("noul", "bool"):
                return self.fail(400, "LANCET answers one yes/no question, risky; remove classifier.levels and classifier.extraQuestions")
            result = predictor.score(command, "bash")
            if result["score"] is None:
                return self.fail(400, f"LANCET gave no score: {result['reason']}")
            tokens = len(predictor.tokenizer.encode(command).ids)
            self.reply(200, {"model": name, "answers": {"risky": {"type": "noul", "noul": result["score"]}},
                             "usage": {"input_tokens": tokens, "output_tokens": 0}})

        def log_message(self, fmt, *args):
            # One line per request, for debugging the extension's calls.
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))
            sys.stderr.flush()

    # As PID 1 in a container, Python ignores SIGTERM without a handler, and `docker stop` waits out its timeout.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"{name} listening on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
