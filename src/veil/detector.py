"""The trained model as a detector, and the combined detector: model + rules (Day 2 step 5, decision D-017).

ModelDetector reads any text and returns spans, like the rules and Presidio:
  text -> 256-token windows -> model picks a tag per token -> tags turned back into character spans
  -> spans from overlapping windows merged.

CombinedDetector = model + rules:
  1. a rule span confirmed by a checksum (Aadhaar: Verhoeff, card: Luhn) wins over any span it covers
     (the model's label for the same digits is replaced, e.g. BANK_ACCOUNT -> AADHAAR)
  2. otherwise everything from both detectors is pooled; where spans overlap, the longer one wins.
     So the combination never hides less than the model alone: a card number found inside a longer
     model span (a UPI ID like ccpay.5555555555554444@bank) does not cut that span short.
"""

from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from veil.combining import Combined, combine, longest_wins  # noqa: F401  (combine: used by tests)
from veil.data.bio import MAX_LEN, STRIDE, decode
from veil.spans import Span

CHECKPOINT = Path("models/checkpoints/best")


class ModelDetector:
    def __init__(self, checkpoint: Path = CHECKPOINT, device: str | None = None, max_tokens: int = 4096):
        if not checkpoint.exists():
            raise FileNotFoundError(f"no trained model at {checkpoint}: run scripts/train.py first")
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForTokenClassification.from_pretrained(checkpoint, dtype=torch.float32)
        self.model.to(self.device).eval()
        self.max_tokens = max_tokens

    @torch.no_grad()
    def detect_many(self, texts: list[str]) -> list[list[Span]]:
        enc = self.tok(texts, truncation=True, max_length=MAX_LEN, stride=STRIDE,
                       return_overflowing_tokens=True, return_offsets_mapping=True)
        n = len(enc["input_ids"])
        doc_of = enc["overflow_to_sample_mapping"]            # which text each window came from
        found: list[list[Span]] = [[] for _ in texts]
        order = sorted(range(n), key=lambda i: len(enc["input_ids"][i]))
        i = 0
        while i < n:                                           # batches of similar length, <= max_tokens
            j = i
            while j < n and len(enc["input_ids"][order[j]]) * (j - i + 1) <= self.max_tokens:
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]
            width = max(len(enc["input_ids"][k]) for k in idx)
            ids = torch.tensor([enc["input_ids"][k] + [self.tok.pad_token_id] * (width - len(enc["input_ids"][k]))
                                for k in idx], device=self.device)
            mask = torch.tensor([[1] * len(enc["input_ids"][k]) + [0] * (width - len(enc["input_ids"][k]))
                                 for k in idx], device=self.device)
            tags = self.model(input_ids=ids, attention_mask=mask).logits.argmax(-1).tolist()
            for k, t in zip(idx, tags):
                d = doc_of[k]
                found[d] += decode(texts[d], enc["offset_mapping"][k], t[:len(enc["input_ids"][k])])
            i = j
        return [longest_wins(f) for f in found]               # windows overlap: merge their spans

    def detect(self, text: str) -> list[Span]:
        return self.detect_many([text])[0]


class CombinedDetector(Combined):
    def __init__(self, model: ModelDetector | None = None):
        super().__init__(model or ModelDetector())
