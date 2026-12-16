"""Generate Indian training documents with Gemini (Day 2 step 1, decision D-014).

Two stages:
  1. ask  : send "jobs" to Gemini. Each job asks for DOCS_PER_JOB tagged documents of one kind.
            Every reply is saved to data/cache/gemini_gen/<PROMPT_VERSION>/ the moment it arrives.
            Jobs already in the cache are skipped, so the script can stop and resume at any time.
            Requests are spaced out (--interval) to stay inside the free tier's limits.
  2. build: read every cached reply, turn tags into spans, put in fresh fake Aadhaar/PAN/card values,
            check every document with the test-set validator, and save the good ones to
            data/generated/gemini_indian.jsonl. Rejected documents are counted with their reason.

Usage:
  uv run python scripts/generate_indian.py --jobs 2        ask for the first 2 jobs only (a sample), then build
  uv run python scripts/generate_indian.py                 ask for all jobs (resumes), then build
  uv run python scripts/generate_indian.py --build-only    only rebuild the dataset from the cache
"""

import argparse
import json
import os
import random
import re
import string
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

from veil.labels import LABEL_NAMES
from veil.rules import detect as rules_detect
from veil.rules.checksums import luhn_check_digit, verhoeff_check_digit
from veil.spans import Span
from veil.testset import HEADER, KINDS, TAG, Doc, InvalidTestSet, parse_tagged, save, validate

PROMPT_VERSION = "v5"            # change this whenever the prompt changes: old replies stay in their own folder
CACHE = Path("data/cache/gemini_gen") / PROMPT_VERSION
# Versions whose replies go into the dataset. v1 did not ask for company emails to be tagged; v3 produced
# caricatured documents (data placed where it never appears in real life), so both are left out.
BUILD_VERSIONS = ["v2", "v4", "v5"]
OUT = Path("data/generated/gemini_indian.jsonl")
DOCS_PER_JOB = 15               # more per request: the free tier limits requests per day, not documents
TOTAL_JOBS = 175                 # about 2,600 documents before rejections

# ---------- what each job asks for (fixed by a seed, so job 17 is always the same request) ----------

SCENARIOS = {
    "resume": ["software engineer CV", "nurse's resume", "chartered accountant profile", "fresh graduate resume",
               "teacher's job application", "sales executive CV", "data analyst resume", "civil engineer CV",
               "hotel management trainee resume", "government job application form"],
    "bank_email": ["KYC update request", "loan EMI reminder", "credit card statement", "fixed deposit maturity notice",
                   "UPI transaction dispute", "account opening confirmation", "cheque bounce notice",
                   "home loan sanction letter", "NEFT failure alert", "insurance premium auto-debit"],
    "support_email": ["telecom SIM replacement", "e-commerce refund", "airline baggage claim", "broadband outage",
                      "hospital appointment change", "electricity bill complaint", "food delivery issue",
                      "college admission query", "gas cylinder booking", "car service booking"],
    "chat": ["WhatsApp chat between family members", "roommates splitting rent", "colleagues on Slack",
             "customer chatting with a bank bot", "friends planning a trip", "landlord and tenant",
             "parent and school teacher", "freelancer and client", "IT helpdesk chat", "matrimony site chat"],
    "code": ["Python script with config", ".env file and README", "Node.js server snippet", "Dockerfile and compose file",
             "SQL seed data", "Jupyter notebook cell", "shell deploy script", "Java Spring properties",
             "log file excerpt from a server", "GitHub issue with a stack trace"],
    "mixed": ["hospital discharge summary", "rental agreement", "police complaint (FIR) draft", "insurance claim form",
              "school admission form", "visa application notes", "meeting minutes", "court affidavit draft",
              "employee onboarding form", "travel itinerary with booking details"],
}
REGIONS = ["Tamil", "Telugu", "Kannada", "Malayalam", "Marathi", "Gujarati", "Punjabi", "Bengali", "Odia",
           "Assamese", "Hindi-speaking north Indian", "Kashmiri", "Konkani", "Manipuri", "Naga", "Muslim",
           "Christian (Kerala or Goa)", "Parsi", "Sikh", "Rajasthani", "Bihari", "Sindhi"]
TONES = {
    "resume": ["formal", "concise bullet points", "plain text pasted from a PDF", "form-style fields"],
    "bank_email": ["automated system notice", "formal letter", "short alert", "formal with legal fine print"],
    "support_email": ["polite and formal", "brief and frustrated", "agent reply following a template",
                      "email thread with a quoted earlier message"],
    "chat": ["casual, short messages", "mostly English with an occasional Hindi or regional word, used naturally",
             "work chat, to the point", "mixed: some long messages, some one-word replies"],
    "code": ["working code with comments", "config files", "logs and stack traces", "README or docs"],
    "mixed": ["official form", "formal letter", "notes typed quickly by a professional", "structured record"],
}
# Labels each job is nudged towards, per kind: only the ones that really appear in that kind of document.
FOCUS = {
    "resume": ["PERSON", "EMAIL", "PHONE", "ADDRESS", "DOB", "ORG", "OTHER_ID", "PAN", "AADHAAR", "PASSPORT"],
    "bank_email": ["BANK_ACCOUNT", "CARD_NUMBER", "UPI_ID", "PAN", "AADHAAR", "OTHER_ID", "PHONE", "ADDRESS",
                   "PASSWORD", "EMAIL"],
    "support_email": ["OTHER_ID", "PHONE", "EMAIL", "ADDRESS", "UPI_ID", "BANK_ACCOUNT", "CARD_NUMBER",
                      "PASSPORT", "IP_ADDRESS", "PERSON"],
    "chat": ["PHONE", "UPI_ID", "PASSWORD", "ADDRESS", "BANK_ACCOUNT", "EMAIL", "OTHER_ID", "AADHAAR",
             "CARD_NUMBER", "API_KEY"],
    "code": ["API_KEY", "PASSWORD", "IP_ADDRESS", "EMAIL", "OTHER_ID", "PERSON", "PHONE", "BANK_ACCOUNT",
             "AADHAAR", "PAN"],
    "mixed": ["DOB", "ADDRESS", "AADHAAR", "PAN", "PASSPORT", "OTHER_ID", "PHONE", "BANK_ACCOUNT", "ORG",
              "PERSON"],
}

LABEL_GUIDE = """\
PERSON: people's names (full or partial). Not job titles, not famous people used as examples.
ORG: named companies, banks, hospitals, schools, government offices. Not products (Google Pay, Excel).
ADDRESS: a street address with the city/state/PIN next to it, as one tag. Not a city on its own.
PHONE: phone or fax numbers, including +91 and toll-free numbers. Not short codes like 100 or 1930.
EMAIL: every email address, including company, support, alert and no-reply addresses.
DOB: dates of birth only. Other dates (meetings, deadlines, expiry) are NOT tagged.
BANK_ACCOUNT: bank or loan account numbers, IBANs. Not IFSC, SWIFT or MICR codes.
CARD_NUMBER: full debit/credit card numbers. Not expiry dates. A CVV is PASSWORD.
AADHAAR: 12-digit Aadhaar numbers. Not masked ones like XXXX XXXX 1234.
PAN: PAN numbers (5 letters, 4 digits, 1 letter).
UPI_ID: UPI addresses like name@okhdfc.
PASSPORT: passport numbers.
IP_ADDRESS: IPv4 or IPv6 addresses.
API_KEY: API keys, tokens, session IDs, secrets: the value only, not the variable name.
PASSWORD: passwords, PINs, OTPs, CVVs, door codes: the value only.
OTHER_ID: IDs pointing to a person or their account: customer/employee/policy/member ID, username, roll number,
  patient ID (UHID/MRN), vehicle registration, driving licence, voter ID, device serial, MAC address.
NOT tagged: order/invoice/ticket/claim/transaction numbers, UTR, PNR, cheque numbers, IFSC, GSTIN,
  amounts of money, ordinary dates, cities alone, last 4 digits alone, already-masked values, placeholders."""


def job_spec(job: int) -> dict:
    rng = random.Random(f"veil-gen-{PROMPT_VERSION}-{job}")
    kind = KINDS[job % len(KINDS)]
    return {
        "job": job,
        "kind": kind,
        "scenarios": rng.sample(SCENARIOS[kind], 4),
        "regions": rng.sample(REGIONS, 4),
        "tone": rng.choice(TONES[kind]),
        "focus": rng.sample(FOCUS[kind], 4),
    }


def make_prompt(spec: dict) -> str:
    return f"""You are creating synthetic training data for a privacy tool that finds personal data in Indian text.
Every value must be invented: never use a real person's details.

Write {DOCS_PER_JOB} different documents of the kind "{spec['kind']}". Ideas to mix: {", ".join(spec['scenarios'])}.
Use names and places from these backgrounds: {", ".join(spec['regions'])}. Style: {spec['tone']}.
Length: 60 to 250 words each, and vary it. Vary the layout too (fields, paragraphs, lists, tables, code, logs).

Realism matters more than anything else. Each document must read like a real one that an actual Indian bank,
company, hospital, office or person would write or send:
- Personal data appears only where it would appear in real life. A resume never contains passwords or UPI IDs;
  a password appears in an IT helpdesk chat, a config file or a "your temporary password" email, not in a cover letter.
- Where they fit naturally, include some of: {", ".join(spec['focus'])}. Leave out any that would be unnatural.
- No caricature or stereotypes. Do not use phrases like "Arrey yaar", "Namaste ji", "boss", "ji" or jokes about food,
  chai or cricket to make text sound Indian. The Indian context comes from names, places, institutions, ID formats
  and how real offices write. Indians mostly write in ordinary English; an occasional Hindi or regional word in a
  casual chat is fine.
- Real-world texture: email headers and signatures, disclaimers, reference lines, quoted replies, timestamps,
  form field names, real-looking typos in casual chats only.
- Invent plausible names for companies, banks and hospitals rather than using famous real brands.
- Values must look random, not like placeholders: never 98765 43210, 1234567890, ABCDE1234F, "abc123",
  sequential digits, or keys like "aBcDeF123456".
Exactly two of the {DOCS_PER_JOB} documents must contain NO personal data at all, but should include look-alikes
that must stay untagged (order numbers, IFSC codes, amounts, dates, ticket numbers).

Wrap every piece of personal data in a tag: ⟦LABEL|value⟧, for example ⟦PERSON|Kavya Reddy⟧ or ⟦PHONE|+91 98450 12873⟧.
The tag holds only the value (no surrounding quotes, labels or punctuation). Tag every occurrence.
Email addresses are always tagged, wherever they appear: in From:/To:/Cc: header lines, signatures and body text,
and also company, support and no-reply addresses, e.g. "From: ⟦EMAIL|alerts@meridianbank.co.in⟧".
Allowed labels and what they cover:
{LABEL_GUIDE}

Output format: start each document with a line "### doc-N {spec['kind']}" (N = 1..{DOCS_PER_JOB}), then the document text.
Output nothing else: no explanations, no markdown code fences around the whole answer."""


# ---------- stage 1: ask Gemini ----------

class QuotaExhausted(Exception):
    pass


def ask(client, model: str, prompt: str) -> str:
    """One request, with patient retries for 'too many requests per minute' and server hiccups."""
    from google.genai import errors, types
    config = types.GenerateContentConfig(temperature=1.0)
    # Less "thinking" before answering: faster replies, and writing these documents needs little planning.
    config.thinking_config = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
    for attempt in range(1, 6):
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            if not resp.text:
                raise RuntimeError(f"empty reply (finish reason: {resp.candidates[0].finish_reason if resp.candidates else 'none'})")
            return resp.text
        except errors.ClientError as e:
            if e.code != 429:
                raise
            msg = str(e)
            if "PerDay" in msg or "per day" in msg.lower():
                raise QuotaExhausted(msg[:300]) from e
            m = re.search(r"retryDelay['\"]?:\s*['\"](\d+)", msg)
            wait = int(m.group(1)) + 2 if m else 60
            print(f"   rate limit (per minute); waiting {wait} s, attempt {attempt}/5")
            time.sleep(wait)
        except errors.ServerError as e:
            print(f"   server error {e.code}; waiting 30 s, attempt {attempt}/5")
            time.sleep(30)
    raise RuntimeError("gave up after 5 attempts")


def seconds_until_quota_reset() -> float:
    """Gemini's free daily limits reset at midnight US Pacific time. Add 10 minutes to be safe."""
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=10, second=0, microsecond=0)
    return (midnight - now).total_seconds()


def run_jobs(model: str, n_jobs: int, interval: float, wait_for_quota: bool = False) -> None:
    load_dotenv()
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is missing: put it in .env (see .env.example)")
    from google import genai
    client = genai.Client()           # reads GEMINI_API_KEY from the environment; the key is never printed
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [j for j in range(n_jobs) if not (CACHE / f"job-{j:04d}.json").exists()]
    print(f"{n_jobs - len(todo)} of {n_jobs} jobs already cached; {len(todo)} to ask, one every {interval:.0f} s")
    last = 0.0
    for i, job in enumerate(todo, 1):
        time.sleep(max(0.0, interval - (time.monotonic() - last)))
        last = time.monotonic()
        spec = job_spec(job)
        prompt = make_prompt(spec)
        while True:
            try:
                text = ask(client, model, prompt)
                break
            except QuotaExhausted as e:
                if not wait_for_quota:
                    print(f"\nDaily free quota used up. Progress is saved; run the same command again tomorrow.\n   {e}")
                    return
                wait = seconds_until_quota_reset()
                print(f"\nDaily free quota used up ({datetime.now():%H:%M}). Waiting {wait / 3600:.1f} h for the reset "
                      f"(midnight US Pacific), then continuing.", flush=True)
                time.sleep(wait)
        record = {"spec": spec, "model": model, "prompt": prompt, "reply": text,
                  "created": datetime.now().isoformat(timespec="seconds")}
        path = CACHE / f"job-{job:04d}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1))
        os.replace(tmp, path)           # atomic: a crash never leaves a half-written cache file
        print(f"[{i}/{len(todo)}] {datetime.now():%H:%M} job {job} ({spec['kind']}) saved, {len(text)} characters", flush=True)


# ---------- stage 2: build the dataset ----------

def fake_aadhaar(rng: random.Random) -> str:
    payload = rng.choice("23456789") + "".join(rng.choice(string.digits) for _ in range(10))
    n = payload + verhoeff_check_digit(payload)
    sep = rng.choice([" ", " ", "", "-"])
    return sep.join([n[:4], n[4:8], n[8:]])


def fake_pan(rng: random.Random) -> str:
    L = string.ascii_uppercase
    return ("".join(rng.choice(L) for _ in range(3)) + rng.choice("PPPPPCFHT") + rng.choice(L)
            + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(L))


def fake_card(rng: random.Random) -> str:
    prefix, length = rng.choice([("4", 16), ("51", 16), ("53", 16), ("2221", 16), ("60", 16), ("65", 16),
                                 ("508", 16), ("37", 15), ("36", 14)])
    payload = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    n = payload + luhn_check_digit(payload)
    if rng.random() < 0.5:
        return n
    groups = [4, 6, 5] if length == 15 else [4, 6, 4] if length == 14 else [4, 4, 4, 4]
    out, i = [], 0
    for g in groups:
        out.append(n[i:i + g])
        i += g
    return rng.choice([" ", "-"]).join(out)


REPLACE = {"AADHAAR": fake_aadhaar, "PAN": fake_pan, "CARD_NUMBER": fake_card}
# Formats the rules find almost without false alarms (precision 0.95-1.0 on the test set). If the rules find one of
# these where Gemini put no tag, Gemini forgot a tag, and training on it would teach the model to leak (D-014).
MUST_BE_TAGGED = {"EMAIL", "AADHAAR", "PAN", "CARD_NUMBER", "UPI_ID", "IP_ADDRESS"}


# Gemini often leaves these untagged (email header lines, IPs in logs and configs). Their rules were never or almost
# never wrong on the test set (precision 0.98 and 1.0), so a missing tag is added instead of throwing the document away.
AUTO_TAG = {"EMAIL", "IP_ADDRESS"}


def not_personal_ip(value: str) -> bool:
    """Addresses that point to no one: 'any address', this computer (127.x) and network masks (255.x)."""
    return value == "0.0.0.0" or value.startswith(("127.", "255."))


def drop_non_personal_ips(doc: Doc) -> int:
    before = len(doc.spans)
    doc.spans = [s for s in doc.spans
                 if not (s.label == "IP_ADDRESS" and not_personal_ip(doc.text[s.start:s.end]))]
    return before - len(doc.spans)


def add_missing_tags(doc: Doc) -> Counter:
    """Add AUTO_TAG spans the rules find where Gemini put no tag. Returns how many were added per label (D-014)."""
    added = [p for p in rules_detect(doc.text)
             if p.label in AUTO_TAG and not any(s.start < p.end and p.start < s.end for s in doc.spans)
             and not (p.label == "IP_ADDRESS" and not_personal_ip(doc.text[p.start:p.end]))]
    doc.spans = sorted(doc.spans + [Span(p.start, p.end, p.label) for p in added], key=lambda s: s.start)
    return Counter(p.label for p in added)


def missed_tag(doc: Doc) -> str | None:
    for p in rules_detect(doc.text):
        if p.label == "IP_ADDRESS" and not_personal_ip(doc.text[p.start:p.end]):
            continue
        if p.label in MUST_BE_TAGGED and not any(s.start < p.end and p.start < s.end for s in doc.spans):
            return f"untagged {p.label} found by the rules: {doc.text[p.start:p.end]!r}"
    return None


def test_set_values() -> set[str]:
    """ID-type values (8+ characters) from the frozen test set. A training document containing one is dropped, so the
    model cannot recognise a test value from memory (D-012, D-014). Names and organisations are allowed to repeat."""
    from veil.testset import load
    return {d.text[s.start:s.end] for d in load(Path("data/testset/test.jsonl")) for s in d.spans
            if s.label not in ("PERSON", "ORG", "ADDRESS") and s.end - s.start >= 8}


def build() -> None:
    files = sorted(f for v in BUILD_VERSIONS for f in (CACHE.parent / v).glob("job-*.json"))
    if not files:
        sys.exit(f"nothing cached in {CACHE} yet")
    kept: list[Doc] = []
    rejected: Counter = Counter()
    examples: dict[str, str] = {}
    seen_texts: set[str] = set()
    exam_values = test_set_values()
    auto_added: Counter = Counter()
    ips_dropped = 0
    for f in files:
        rec = json.loads(f.read_text())
        job = rec["spec"]["job"]
        rng = random.Random(f"veil-fill-{f.parent.name}-{job}")
        # Gemini is unreliable at checksums, so Aadhaar, PAN and card values are always replaced
        # with fresh fake ones that are valid by construction (D-014).
        reply = rec["reply"].strip().removeprefix("```").removesuffix("```")
        # A common slip: ⟦ORG:name⟧ instead of ⟦ORG|name⟧. Labels are capital letters, so this repair is safe.
        reply = re.sub(r"⟦([A-Z_]+):", r"⟦\1|", reply)
        reply = TAG.sub(lambda m: f"⟦{m.group(1)}|{REPLACE[m.group(1)](rng)}⟧" if m.group(1) in REPLACE else m.group(0),
                        reply)
        headers = list(HEADER.finditer(reply))
        if not headers:
            rejected["reply has no document headers"] += 1
            continue
        for k, h in enumerate(headers, 1):
            # Each document is parsed on its own, so one broken tag loses only that document.
            body = reply[h.end():headers[k].start() if k < len(headers) else len(reply)].strip("\n")
            try:
                text, spans = parse_tagged(body)
            except InvalidTestSet as e:
                rejected["broken tag"] += 1
                examples.setdefault("broken tag", f"job {job} doc {k}: {e}")
                continue
            d = Doc(id=f"gen-{f.parent.name}-{job:04d}-{k}", kind=rec["spec"]["kind"], text=text, spans=spans)
            problems = validate(d)
            if problems:
                reason = re.sub(r"^\[[^\]]+\] span \d+-\d+ ", "", problems[0])
                reason = re.sub(r" '.*?':", ":", reason)
                rejected[reason] += 1
                examples.setdefault(reason, problems[0])
                continue
            ips_dropped += drop_non_personal_ips(d)
            auto_added += add_missing_tags(d)
            miss = missed_tag(d)
            if miss:
                reason = miss.split(":")[0]
                rejected[reason] += 1
                examples.setdefault(reason, f"[{d.id}] {miss}")
                continue
            if len(d.text) < 150:
                rejected["too short (under 150 characters)"] += 1
                continue
            if any(v in d.text for v in exam_values):
                rejected["contains an ID value from the test set"] += 1
                continue
            if d.text in seen_texts:
                rejected["duplicate text"] += 1
                continue
            seen_texts.add(d.text)
            kept.append(d)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    save(kept, OUT)
    total = len(kept) + sum(rejected.values())
    print(f"\nreplies: {len(files)}   documents: {total}   kept: {len(kept)}   rejected: {sum(rejected.values())}")
    for reason, n in rejected.most_common():
        print(f"   {n:4d}  {reason}")
        print(f"         e.g. {examples.get(reason, '')[:150]}")
    print(f"missing tags added automatically: {dict(auto_added)}")
    print(f"tags removed from non-personal IPs (0.0.0.0, 127.x, 255.x): {ips_dropped}")
    print("\nkept documents per kind:", dict(Counter(d.kind for d in kept)))
    counts = Counter(s.label for d in kept for s in d.spans)
    print("marked items per label:")
    for label in LABEL_NAMES:
        print(f"   {label:13s} {counts.get(label, 0):5d}")
    print(f"documents with nothing marked: {sum(1 for d in kept if not d.spans)}")
    print(f"\nsaved {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=TOTAL_JOBS, help=f"how many jobs to run (default all {TOTAL_JOBS})")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between requests (free tier: keep >= 6)")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--wait-for-quota", action="store_true",
                    help="when the daily free limit is reached, wait for the reset instead of stopping")
    args = ap.parse_args()
    if not args.build_only:
        run_jobs(args.model, min(args.jobs, TOTAL_JOBS), args.interval, args.wait_for_quota)
    build()


if __name__ == "__main__":
    main()
