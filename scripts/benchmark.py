"""Speed and memory of the gateway process with each version of the model, on the CPU (Day 5 step 2, D-025).

Each version runs in its own fresh process, one after another (side by side they would slow each other down).
A process loads the gateway code and the detector (model + rules), then masks the same 150 validation documents.
Peak memory is the most RAM the whole process ever held.

Usage: uv run --no-sync python scripts/benchmark.py
"""

import json
import platform
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

N = 150              # documents per version: enough for a steady p95, and the whole benchmark takes about a minute
OUT = Path("eval/results/benchmark.json")
RUNS = [("pytorch", 0), ("fp32", 0), ("int8-all", 0), ("blocks-int8", 0), ("blocks-float", 0),      # threads: 0 = all
        ("pytorch", 1), ("int8-all", 1), ("blocks-int8", 1), ("blocks-float", 1)]                  # names = folders in models/onnx/


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3       # macOS reports bytes, Linux kilobytes


def worker(version: str, threads: int) -> dict:
    start = time.perf_counter()
    import veil.server  # noqa: F401  (the gateway itself, so memory is for the whole service)
    before = rss_mb()
    if version == "pytorch":
        import torch

        from veil.detector import CombinedDetector, ModelDetector
        if threads:
            torch.set_num_threads(threads)
        det = CombinedDetector(ModelDetector(device="cpu"))
    else:
        from veil.onnx_detector import OnnxCombinedDetector, OnnxModelDetector
        det = OnnxCombinedDetector(OnnxModelDetector(Path("models/onnx") / version, threads=threads,
                                                     file="model.onnx" if version == "fp32" else "model.ort"))
    loaded, load_s = rss_mb(), time.perf_counter() - start
    texts = [json.loads(line)["text"] for line in Path("data/mix/val.jsonl").open()]
    docs = random.Random(5).sample(texts, N)
    for t in docs[:5]:
        det.detect(t)                                            # warm-up, not timed
    ms = []
    for t in docs:
        s = time.perf_counter()
        det.detect(t)
        ms.append(1000 * (time.perf_counter() - s))
    ms.sort()
    after_docs = rss_mb()
    det.detect("\n\n".join(docs[:20]))                          # one very long message
    return {"version": version, "threads": threads or "all", "load_s": load_s, "p50_ms": ms[N // 2], "p95_ms": ms[int(N * 0.95)],
            "mb_gateway_only": before, "mb_model_loaded": loaded, "mb_after_docs": after_docs,
            "mb_after_long_message": rss_mb(), "median_chars": sorted(map(len, docs))[N // 2],
            "long_message_chars": sum(map(len, docs[:20]))}


def main():
    if len(sys.argv) == 3:
        print(json.dumps(worker(sys.argv[1], int(sys.argv[2]))))
        return
    rows = []
    print(f"{'version':12s} {'cores':>5s} {'load s':>7s} {'p50 ms':>7s} {'p95 ms':>7s} {'peak MB':>8s} {'+long msg':>9s}")
    for version, threads in RUNS:
        r = subprocess.run([sys.executable, __file__, version, str(threads)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{version} failed:\n{r.stderr[-1500:]}")
        d = json.loads(r.stdout.strip().splitlines()[-1])
        rows.append(d)
        print(f"{version:12s} {d['threads']!s:>5s} {d['load_s']:7.1f} {d['p50_ms']:7.1f} {d['p95_ms']:7.1f} "
              f"{d['mb_after_docs']:8.0f} {d['mb_after_long_message']:9.0f}", flush=True)
    OUT.write_text(json.dumps({"machine": platform.platform(), "documents": N, "runs": rows}, indent=2) + "\n")
    print(f"gateway code alone: {rows[1]['mb_gateway_only']:.0f} MB; median document {rows[0]['median_chars']} characters; "
          f"long message {rows[0]['long_message_chars']} characters\nsaved {OUT}")


if __name__ == "__main__":
    main()
