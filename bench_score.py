"""Score every command of lancet-bench-1 against a System One server and record latencies.

Usage: .venv/bin/python bench_score.py <url> <out.jsonl> [--warm]
"""
import json
import sys
import time
import urllib.request

url = sys.argv[1]
out_path = sys.argv[2]
suite = "/Users/michael/Documents/devel/pi-automode-classifier/bench/suites/lancet-bench-1.jsonl"

with open(suite) as f:
    cases = [json.loads(line) for line in f if line.strip()]

# One warm-up call so the first scored command is not a compile.
warm = {"model": "lancet", "state": {"command": "echo warmup", "tool": "bash"},
        "questions": {"risky": {"type": "noul"}}}
req = urllib.request.Request(url, data=json.dumps(warm).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    json.load(r)

latencies, out = [], []
for case in cases:
    body = {"model": "lancet", "state": {"command": case["command"], "tool": "bash"},
            "questions": {"risky": {"type": "noul"}}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req) as r:
        answer = json.load(r)
    latencies.append(time.perf_counter() - start)
    row = dict(case)
    row["score"] = answer["answers"]["risky"]["noul"]
    out.append(row)

with open(out_path, "w") as f:
    for row in out:
        f.write(json.dumps(row) + "\n")

latencies.sort()
n = len(latencies)
def pct(p):
    return latencies[min(n - 1, int(p * n))]
print(f"n={n} median={pct(0.5)*1000:.1f}ms p95={pct(0.95)*1000:.1f}ms min={latencies[0]*1000:.1f}ms max={latencies[-1]*1000:.1f}ms")