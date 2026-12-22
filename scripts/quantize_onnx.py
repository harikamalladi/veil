"""Shrink the ONNX model to int8 and compare settings on the VALIDATION set, never the test set (Day 5 step 1, D-024).

Usage:
  uv run --no-sync python scripts/quantize_onnx.py build           make every variant in models/onnx/
  uv run --no-sync python scripts/quantize_onnx.py pack            turn the chosen variant into model.ort, the file the server loads
  uv run --no-sync python scripts/quantize_onnx.py score fp32      score one variant on validation (several can run at once)
"""

import argparse
import importlib.util
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path("models/onnx")
VARIANTS = {   # name: (operations to shrink, one scale per row?)
    "int8-layers": (["MatMul"], False),
    "int8-layers-pc": (["MatMul"], True),
    "int8-all": (["MatMul", "Gather"], False),        # Gather = the word-piece table lookup
    "int8-all-pc": (["MatMul", "Gather"], True),
}


def build():
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = ROOT / "prepared.onnx"
    quant_pre_process(str(ROOT / "fp32/model.onnx"), str(pre), skip_symbolic_shape=True)
    for name, (ops, per_channel) in VARIANTS.items():
        out = ROOT / name
        out.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(str(pre), str(out / "model.onnx"), weight_type=QuantType.QInt8,
                         op_types_to_quantize=ops, per_channel=per_channel)
        shutil.copy(ROOT / "fp32/tokenizer.json", out / "tokenizer.json")
        print(f"{name}: {(out / 'model.onnx').stat().st_size / 1e6:.0f} MB")
    pre.unlink()


def pack(name: str = "int8-all"):
    """ONNX Runtime's own format, which can be memory-mapped (used straight from disk) instead of copied into memory:
    peak memory 615 -> 430 MB with the same results (D-025). EXTENDED, not ALL: ALL adds steps tied to one processor type."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    out = ROOT / name / "model.ort"
    opts.optimized_model_filepath = str(out)
    opts.add_session_config_entry("session.save_model_format", "ORT")
    ort.InferenceSession(str(ROOT / name / "model.onnx"), opts, providers=["CPUExecutionProvider"])
    print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")


def score(name: str, threads: int):
    from transformers import AutoTokenizer

    from veil.data.bio import IGNORE_ID
    spec = importlib.util.spec_from_file_location("train", "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)             # the same batching and item counting as during training
    tok = AutoTokenizer.from_pretrained("models/checkpoints/best")
    windows = train.load_windows(tok, "val")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(ROOT / name / "model.onnx"), opts, providers=["CPUExecutionProvider"])
    tp, fp, fn = Counter(), Counter(), Counter()
    start = time.perf_counter()
    for batch in train.batches(windows, 4096, random.Random(0), shuffle=False):
        n = max(len(w["input_ids"]) for w in batch)
        ids = np.array([w["input_ids"] + [tok.pad_token_id] * (n - len(w["input_ids"])) for w in batch], dtype=np.int64)
        mask = np.array([[1] * len(w["input_ids"]) + [0] * (n - len(w["input_ids"])) for w in batch], dtype=np.int64)
        pred = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].argmax(-1).tolist()
        for w, p in zip(batch, pred):
            gold = w["labels"]
            g = train.entities(gold)
            e = train.entities([IGNORE_ID if t == IGNORE_ID else p[i] for i, t in enumerate(gold)])
            tp.update(x[2] for x in g & e)
            fp.update(x[2] for x in e - g)
            fn.update(x[2] for x in g - e)
    T, P, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    f1 = {lab: 2 * tp[lab] / (2 * tp[lab] + fp[lab] + fn[lab]) for lab in sorted(tp | fn)}
    r = {"variant": name, "mb": round((ROOT / name / "model.onnx").stat().st_size / 1e6), "precision": T / (T + P),
         "recall": T / (T + N), "f1": 2 * T / (2 * T + P + N), "seconds": time.perf_counter() - start, "f1_per_label": f1}
    out = Path("eval/results/quantization")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
    worst = sorted(f1.items(), key=lambda kv: kv[1])[:4]
    print(f"SCORE {name:15s} {r['mb']:4d} MB  P {r['precision']:.4f}  R {r['recall']:.4f}  F1 {r['f1']:.4f}  "
          f"{r['seconds']:.0f} s  weakest: {', '.join(f'{k} {v:.2f}' for k, v in worst)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "pack", "score"])
    ap.add_argument("variant", nargs="?", choices=["fp32", *VARIANTS])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.action == "score":
        score(a.variant or ap.error("name a variant to score"), a.threads)
    else:
        {"build": build, "pack": pack}[a.action]()
