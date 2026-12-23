"""The shrunk (int8 ONNX) model as a detector, without PyTorch: this is what the server runs (D-024).

Windows are run one at a time on purpose. An int8 model rounds according to the largest values in the whole batch,
so in a batch a message's result would depend on its neighbours. Alone, the same message always gives the same
spans, which keeps stand-ins stable as a conversation grows (D-018).
"""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from veil.combining import Combined, longest_wins
from veil.data.bio import MAX_LEN, STRIDE, decode
from veil.spans import Span

MODEL_DIR = Path("models/onnx/blocks-int8")


class OnnxModelDetector:
    def __init__(self, model_dir: Path | None = None, threads: int = 0, file: str = "model.ort"):
        folder = Path(model_dir or os.environ.get("VEIL_MODEL_DIR") or MODEL_DIR)
        for name in (file, "tokenizer.json"):
            if not (folder / name).exists():
                raise FileNotFoundError(f"{folder / name} is missing: run scripts/export_onnx.py, then "
                                        f"scripts/quantize_onnx.py build and pack (or set VEIL_MODEL_DIR)")
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(MAX_LEN, stride=STRIDE)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads          # 0 = let ONNX Runtime decide
        if file.endswith(".ort"):                    # use the file straight from disk instead of copying it (D-025)
            opts.add_session_config_entry("session.use_memory_mapped_ort_model", "1")
            opts.add_session_config_entry("session.use_ort_model_bytes_for_initializers", "1")
        self.session = ort.InferenceSession(str(folder / file), opts, providers=["CPUExecutionProvider"])

    def detect(self, text: str) -> list[Span]:
        first = self.tok.encode(text)
        found: list[Span] = []
        for window in [first, *first.overflowing]:
            logits = self.session.run(None, {"input_ids": np.array([window.ids], dtype=np.int64),
                                             "attention_mask": np.array([window.attention_mask], dtype=np.int64)})[0]
            found += decode(text, window.offsets, logits[0].argmax(-1).tolist())
        return longest_wins(found)

    def detect_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.detect(t) for t in texts]


class OnnxCombinedDetector(Combined):
    """What the gateway uses: the int8 model + the rules."""
    def __init__(self, model: OnnxModelDetector | None = None):
        super().__init__(model or OnnxModelDetector())
