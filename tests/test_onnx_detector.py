"""The int8 ONNX detector (D-024): no PyTorch, same windows as training, and stable results."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from veil.onnx_detector import MODEL_DIR, OnnxCombinedDetector, OnnxModelDetector

needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="int8 model not built")


def test_missing_model_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_onnx"):
        OnnxModelDetector(tmp_path)


def test_server_side_code_never_imports_pytorch():
    code = ("import sys, veil.server, veil.onnx_detector; "
            "bad = {'torch', 'transformers', 'pandas', 'spacy'} & set(sys.modules); sys.exit(str(bad) if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@needs_model
def test_finds_items_and_is_stable_as_a_conversation_grows():
    det = OnnxCombinedDetector()
    text = "Hi, I'm Kavya Reddy. My PAN is BQRPK4821M and you can reach me at kavya.r@okhdfcbank via UPI."
    alone = det.detect_many([text])[0]
    found = {(text[s.start:s.end], s.label) for s in alone}
    assert {("Kavya Reddy", "PERSON"), ("BQRPK4821M", "PAN"), ("kavya.r@okhdfcbank", "UPI_ID")} <= found
    assert det.detect_many([text, "A much longer second message. " * 40])[0] == alone


@needs_model
def test_tokenizer_gives_the_same_windows_as_training():
    transformers = pytest.importorskip("transformers")
    path, ckpt = Path("data/mix/val.jsonl"), Path("models/checkpoints/best")
    if not path.exists() or not ckpt.exists():
        pytest.skip("training data or checkpoint not here")
    hf = transformers.AutoTokenizer.from_pretrained(ckpt)
    det = OnnxModelDetector()
    for line in path.open().readlines()[:400]:
        text = json.loads(line)["text"]
        a = hf(text, truncation=True, max_length=256, stride=64, return_overflowing_tokens=True,
               return_offsets_mapping=True)
        first = det.tok.encode(text)
        windows = [first, *first.overflowing]
        assert [w.ids for w in windows] == a["input_ids"]
        assert [w.offsets for w in windows] == [[tuple(o) for o in x] for x in a["offset_mapping"]]
