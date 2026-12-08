# Design decisions

Every important design choice goes here, so we can remember why we made it.
Copy the template for each new decision. Never delete an old entry. If we change our mind,
add a new entry that says it replaces the old one.

## Template

```
## D-NNN: <short title>
- **Date:** YYYY-MM-DD
- **Status:** proposed | accepted | replaced by D-NNN
- **Context:** what problem we were solving
- **Options considered:** the choices, with their pros and cons
- **Decision:** what we picked
- **Why:** the main reasons
- **Consequences:** what this makes easier or harder later
```

---

## D-001: Training dataset: ai4privacy open-pii-masking-500k (English only)
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** We need labelled PII training data that we're allowed to use and to publish a model from.
- **Options considered:**
  - `ai4privacy/pii-masking-400k`: custom license, academic and non-commercial use only. Derivative works need written permission.
  - `ai4privacy/open-pii-masking-500k-ai4privacy`: CC-BY-4.0, about 580k rows in 8 languages, with span labels.
- **Decision:** Use open-pii-masking-500k and keep only the English rows.
- **Why:** CC-BY-4.0 lets us train on it and publish the model, as long as we give credit. The 400k license forbids that.
- **Consequences:**
  - We must credit ai4privacy in the README and the model card.
  - Its labels (GIVENNAME, SURNAME, TAXNUM and so on) need mapping to ours.
  - It has no Indian ID types, so we add Gemini-generated Indian examples.

## D-002: Detector model: DeBERTa-v3-small
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** We need a small token-classification model that trains on MPS in a few hours and runs fast on CPU after ONNX int8 export.
- **Options considered:**
  - DeBERTa-v3-small: very proven for PII tagging, exports to ONNX reliably, about 150 MB at int8.
  - ModernBERT-base: newer, and its tokenizer is better with code. But there's no small version, and its MPS and ONNX support is less mature.
- **Decision:** DeBERTa-v3-small, trained in fp32.
- **Why:** It's the lowest-risk choice for a 4-day sprint and it fits within Render's 512 MB of RAM.
- **Consequences:** We can't train in fp16, because DeBERTa has known instability there, so training is a bit slower. Code and API keys may split into many tokens, but rules help cover those.

## D-003: Python tooling: uv with Python 3.12
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** The Mac only has the system Python 3.9, which is too old for current ML libraries.
- **Options considered:**
  - Homebrew Python plus `venv` plus `pip`: the classic route, with more manual steps.
  - conda: heavy.
  - uv: one fast tool that installs Python, creates the environment and locks exact versions.
- **Decision:** uv, with Python 3.12.
- **Why:** uv is simple and reproducible: `uv.lock` pins exact versions, and the Docker build can use the same lock file. Python 3.12 is well supported by PyTorch, transformers and onnxruntime.
- **Consequences:** Commands are run as `uv run ...`.

## D-004: Test set authorship: drafted by Claude, hand-checked by the user
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** The 150-document test set must be independent of the training data, which Gemini generates.
- **Options considered:**
  - Written fully by hand: most independent, but too slow.
  - Drafted by Claude and hand-checked: a different model and prompt from the training data.
  - A mix of both.
- **Decision:** Claude drafts the documents with a different prompt and style from the training generator. The user checks and fixes every label.
- **Why:** This keeps the test set independent of the training data while still fitting into Day 1–2.
- **Consequences:** We record the test file's hash to freeze it, and a script checks it has no overlap with the training data.

## D-005: Label set (PROPOSED: confirm at the walkthrough)
- **Date:** 2026-12-08
- **Status:** proposed
- **Context:** We need one fixed list of sensitive types for training, rules and evaluation.
- **Proposed labels (15):**
  - PERSON, ORG, ADDRESS, PHONE, EMAIL, DOB
  - BANK_ACCOUNT, CARD_NUMBER, AADHAAR, PAN, UPI_ID, IFSC, PASSPORT
  - API_KEY, PASSWORD
- **Open questions:**
  - Should ORG be masked? It's optional and can hurt answer quality.
  - Should we keep IFSC? It identifies a bank branch, not a person.
  - Should we add IP_ADDRESS?
- **DOB rule:** a date is labelled DOB only when birth words appear nearby. Other dates are not sensitive, so tasks like "extract the dates" still work.
