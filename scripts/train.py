"""Fine-tune DeBERTa-v3-small to tag sensitive data (Day 2 steps 3-4, decision D-016).

One training step:
  1. take a batch of windows (token ids + correct tags)
  2. forward pass: the model scores all 33 tags for every token
  3. loss: how wrong it was (cross-entropy; tokens tagged -100 are skipped)
  4. backward pass: PyTorch works out, for every weight, which direction lowers the loss (the gradients)
  5. optimizer step: AdamW nudges every weight a little in that direction (size = learning rate)
Every --eval-every steps it scores the validation set, saves the best model so far (models/checkpoints/best)
and a resume point (models/checkpoints/last).

Usage:
  uv run python scripts/train.py --max-minutes 10 --out models/checkpoints/pilot     the pilot
  uv run python scripts/train.py --epochs 2                                          a full run
  uv run python scripts/train.py --epochs 2 --resume                                 continue a stopped run
"""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from veil.data.bio import IGNORE_ID, TAGS, encode
from veil.labels import LABEL_NAMES
from veil.spans import Span

MODEL = "microsoft/deberta-v3-small"
MIX = Path("data/mix")


def load_windows(tok, split: str) -> list[dict]:
    windows = []
    for line in (MIX / f"{split}.jsonl").open():
        r = json.loads(line)
        spans = [Span(*s) for s in r["spans"]]
        ignore = [Span(a, b, "IGNORE") for a, b in r["ignore"]]
        for w in encode(tok, r["text"], spans, ignore):
            w["source"] = r["source"]
            windows.append(w)
    return windows


ROUND = 64     # batch lengths are rounded up to 64, 128, 192 or 256 tokens


def padded_len(n: int) -> int:
    return -(-n // ROUND) * ROUND


def batches(windows: list[dict], max_tokens: int, rng: random.Random, shuffle: bool) -> list[list[dict]]:
    """Batches holding at most max_tokens (padded) tokens, built from windows of the same rounded length.

    Only 4 lengths (64/128/192/256) and a fixed number of windows per length (4096 / length) means the GPU sees just a
    handful of batch shapes. With every batch a different shape, its memory cache kept growing until the Mac had to
    swap, and training slowed from 35 to 11 steps a minute (D-016). A token budget keeps memory steady too."""
    by_len: dict[int, list[int]] = {}
    for j, w in enumerate(windows):
        by_len.setdefault(padded_len(len(w["input_ids"])), []).append(j)
    groups = []
    for length, idx in sorted(by_len.items()):
        if shuffle:
            rng.shuffle(idx)
        size = max(1, max_tokens // length)
        groups += [idx[k:k + size] for k in range(0, len(idx), size)]
    if shuffle:
        rng.shuffle(groups)
    return [[windows[j] for j in g] for g in groups]


def collate(batch: list[dict], pad_id: int, device: str) -> dict:
    """Pad every window in the batch to the same length (padding is ignored by the model and the loss)."""
    n = padded_len(max(len(w["input_ids"]) for w in batch))
    def pad(key, value):
        return torch.tensor([w[key] + [value] * (n - len(w[key])) for w in batch], device=device)
    return {"input_ids": pad("input_ids", pad_id), "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_ID)}


def entities(tags: list[int]) -> set[tuple[int, int, str]]:
    """Token tags -> items (first token, last token, label). An I that doesn't continue an item starts one."""
    out, cur = set(), None
    for i, t in enumerate(tags):
        name = "O" if t == IGNORE_ID else TAGS[t]
        if name == "O" or name.startswith("B-") or (cur and name[2:] != cur[2]):
            if cur:
                out.add(tuple(cur))
            cur = [i, i, name[2:]] if name != "O" else None
        else:
            if cur:
                cur[1] = i
            else:
                cur = [i, i, name[2:]]
    if cur:
        out.add(tuple(cur))
    return out


@torch.no_grad()
def evaluate(model, windows, pad_id, device, max_tokens) -> dict:
    """Validation loss plus item-level precision, recall and F1 per label (an item counts only if exactly right)."""
    model.eval()
    tp, fp, fn = Counter(), Counter(), Counter()
    loss_sum, n_batches = 0.0, 0
    tp_src, gold_src = Counter(), Counter()
    for batch in batches(windows, max_tokens, random.Random(0), shuffle=False):
        enc = collate(batch, pad_id, device)
        out = model(**enc)
        loss_sum += out.loss.item()
        n_batches += 1
        pred = out.logits.argmax(-1).tolist()
        for w, p in zip(batch, pred):
            gold_tags = w["labels"]
            pred_tags = [IGNORE_ID if g == IGNORE_ID else p[i] for i, g in enumerate(gold_tags)]
            g_ents, p_ents = entities(gold_tags), entities(pred_tags)
            for e in p_ents & g_ents:
                tp[e[2]] += 1
                tp_src[w["source"]] += 1
            for e in p_ents - g_ents:
                fp[e[2]] += 1
            for e in g_ents - p_ents:
                fn[e[2]] += 1
            gold_src[w["source"]] += len(g_ents)
    model.train()

    def prf(t, f_p, f_n):
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)
    per_label = {lab: prf(tp[lab], fp[lab], fn[lab]) for lab in LABEL_NAMES}
    overall = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    recall_by_source = {s: tp_src[s] / gold_src[s] for s in gold_src if gold_src[s]}
    return {"loss": loss_sum / max(1, n_batches), "overall": overall, "per_label": per_label,
            "recall_by_source": recall_by_source, "gold": {lab: tp[lab] + fn[lab] for lab in LABEL_NAMES}}


def print_eval(ev: dict) -> None:
    p, r, f = ev["overall"]
    src = "  ".join(f"{k} {v:.3f}" for k, v in sorted(ev["recall_by_source"].items()))
    print(f"   validation: loss {ev['loss']:.4f}   P {p:.3f}  R {r:.3f}  F1 {f:.3f}   recall by source: {src}")
    print("   " + "  ".join(f"{lab} {ev['per_label'][lab][2]:.2f}" for lab in LABEL_NAMES), flush=True)


def save(model, tok, path: Path, extra: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    (path / "veil_training.json").write_text(json.dumps(extra, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop after this long (for the pilot)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="tokens per batch (memory: about 7.5 GB at 4096)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out", default="models/checkpoints")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device != "mps":
        print("WARNING: the Apple GPU (MPS) is not available; training on the CPU will be very slow.")
    torch.manual_seed(2026)
    rng = random.Random(2026)
    out = Path(args.out)

    tok = AutoTokenizer.from_pretrained(MODEL)
    t0 = time.time()
    train, val = load_windows(tok, "train"), load_windows(tok, "val")
    print(f"tokenized {len(train)} training and {len(val)} validation windows in {time.time() - t0:.0f} s")

    start_from = out / "last" if args.resume else MODEL
    model = AutoModelForTokenClassification.from_pretrained(
        start_from, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id={t: i for i, t in enumerate(TAGS)},
        # Microsoft stored the weights as 16-bit numbers and Transformers keeps the stored type unless told otherwise.
        # In 16 bits the optimizer's tiny safety constant (1e-8) rounds to 0, giving 0/0 = nan after one step (D-016).
        dtype=torch.float32)
    model.to(device)
    bad = {str(p.dtype) for p in model.parameters()} - {"torch.float32"}
    if bad:
        raise RuntimeError(f"model weights must be 32-bit floats, found {bad}")

    steps_per_epoch = len(batches(train, args.max_tokens, random.Random(0), shuffle=True))
    total_steps = int(steps_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # Warm-up: start with tiny nudges for the first 6% of steps (the new head is random), then shrink them to 0.
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)
    step, best_f1 = 0, -1.0
    if args.resume:
        state = torch.load(out / "last" / "optimizer.pt", map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best_f1 = state["step"], state["best_f1"]
        rng.setstate(state["rng"])
        print(f"resumed at step {step} (best F1 so far {best_f1:.3f})")
    print(f"device {device}   max tokens per batch {args.max_tokens}   steps per epoch {steps_per_epoch}   total steps {total_steps}"
          f"   learning rate {args.lr}", flush=True)

    model.train()
    start, last_print, running, tokens = time.time(), time.time(), [], 0
    stop = False
    epoch = step // steps_per_epoch
    skip = step % steps_per_epoch
    while step < total_steps and not stop:
        for i, batch in enumerate(batches(train, args.max_tokens, rng, shuffle=True)):
            if i < skip:
                continue
            enc = collate(batch, tok.pad_token_id, device)
            loss = model(**enc).loss                     # 2-3. forward pass and loss
            loss.backward()                              # 4. backward pass: gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap extreme nudges
            optimizer.step()                             # 5. nudge the weights
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running.append(loss.item())
            tokens += int(enc["attention_mask"].sum())

            if step % 100 == 0 and device == "mps":
                torch.mps.empty_cache()                  # hand unused cached GPU memory back to the Mac
            if step % 25 == 0:
                el = time.time() - start
                gpu = f"  GPU {torch.mps.driver_allocated_memory() / 1e9:.1f} GB" if device == "mps" else ""
                print(f"step {step}/{total_steps}  epoch {step / steps_per_epoch:.2f}  loss {sum(running) / len(running):.4f}"
                      f"  {step / el * 60:.0f} steps/min  {tokens / el:.0f} tokens/s  {el / 60:.1f} min{gpu}", flush=True)
                running = []
            minutes_up = args.max_minutes and (time.time() - start) / 60 >= args.max_minutes
            if step % args.eval_every == 0 or step == total_steps or minutes_up:
                ev = evaluate(model, val, tok.pad_token_id, device, args.max_tokens)
                if device == "mps":
                    torch.mps.empty_cache()
                print(f"-- step {step}")
                print_eval(ev)
                info = {"step": step, "epochs": step / steps_per_epoch, "val": ev, "args": vars(args)}
                if ev["overall"][2] > best_f1:
                    best_f1 = ev["overall"][2]
                    save(model, tok, out / "best", info)
                    print(f"   new best F1 {best_f1:.3f}: saved {out / 'best'}", flush=True)
                save(model, tok, out / "last", info)
                torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "step": step, "best_f1": best_f1, "rng": rng.getstate()}, out / "last" / "optimizer.pt")
            if step >= total_steps or minutes_up:
                stop = True
                break
        epoch += 1
        skip = 0
    print(f"done: {step} steps in {(time.time() - start) / 60:.1f} min, best validation F1 {best_f1:.3f}")


if __name__ == "__main__":
    main()
