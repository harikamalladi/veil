"""Convert the trained PyTorch model to ONNX (Day 5 step 1, D-024): models/onnx/fp32/model.onnx plus tokenizer.json.

The converted model must give the same tag as the original for every token of a validation sample, in batch
shapes it was not exported with; otherwise the script stops.

Usage: uv run --no-sync python scripts/export_onnx.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

SRC = Path("models/checkpoints/best")
OUT = Path("models/onnx/fp32")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(SRC)
    model = AutoModelForTokenClassification.from_pretrained(SRC, dtype=torch.float32).eval()

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapped = Logits().eval()
    enc = tok(["Meera Krishnan's PAN is ABCPE1234F", "Hello there"], return_tensors="pt", padding=True)
    dims = {0: "batch", 1: "tokens"}
    torch.onnx.export(wrapped, (enc["input_ids"], enc["attention_mask"]), str(OUT / "model.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": dims, "attention_mask": dims, "logits": dims},
                      opset_version=17, dynamo=False)
    # The exporter restores each module's earlier mode; make sure dropout is off before comparing.
    wrapped.eval()
    if any(m.training for m in wrapped.modules()):
        raise SystemExit("the original model is in training mode: the comparison would be meaningless")
    shutil.copy(SRC / "tokenizer.json", OUT / "tokenizer.json")

    sess = ort.InferenceSession(str(OUT / "model.onnx"), providers=["CPUExecutionProvider"])
    texts = [json.loads(line)["text"] for line in Path("data/mix/val.jsonl").open()][:60]
    worst, differ, total = 0.0, 0, 0
    for size in (1, 3, 8):
        for i in range(0, len(texts), size):
            e = tok(texts[i:i + size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.no_grad():
                a = wrapped(e["input_ids"], e["attention_mask"]).numpy()
            b = sess.run(None, {"input_ids": e["input_ids"].numpy(), "attention_mask": e["attention_mask"].numpy()})[0]
            keep = e["attention_mask"].numpy() == 1
            worst = max(worst, float(np.abs(a - b)[keep].max()))
            differ += int((a.argmax(-1) != b.argmax(-1))[keep].sum())
            total += int(keep.sum())
    size_mb = sum(f.stat().st_size for f in OUT.glob("model.onnx*")) / 1e6
    print(f"saved {OUT}/model.onnx ({size_mb:.0f} MB); tokens checked {total}, different tags {differ}, "
          f"largest score difference {worst:.5f}")
    if differ:
        raise SystemExit("the ONNX model does not match the original")


if __name__ == "__main__":
    main()
