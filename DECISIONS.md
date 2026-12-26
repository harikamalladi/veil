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
- **Status:** replaced by D-006 (its licence was misread; see D-006)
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

## D-005: Label set (15 labels)
- **Date:** 2026-12-08
- **Status:** accepted, then extended by D-007 (adds OTHER_ID)
- **Context:** We need one fixed list of sensitive types for training, rules and evaluation.
- **Options considered:** the user's original 15 types; whether to keep IFSC; whether to add IP_ADDRESS; whether ORG is always masked; whether to mask all dates.
- **Decision:**
  - **Labels:** PERSON, ORG, ADDRESS, PHONE, EMAIL, DOB, BANK_ACCOUNT, CARD_NUMBER, AADHAAR, PAN, UPI_ID, PASSPORT, IP_ADDRESS, API_KEY, PASSWORD.
  - **IFSC dropped.** It identifies a bank branch, not a person, so it isn't personal data.
  - **IP_ADDRESS added.** It can identify a user, and it's cheap to catch with a rule.
  - **ORG** is detected and scored like any other label, but masking it is a gateway setting (`mask_org`, on by default). We report answer quality with it on and off.
  - **DOB:** a date is labelled DOB only when birth words appear nearby ("born", "DOB", "date of birth", "D.O.B"). All other dates count as not sensitive.
- **Why:** These labels cover personal and secret data without destroying useful context. Masking every date or bank code would break tasks like "extract the dates" and add little privacy.
- **Consequences:**
  - ai4privacy DATE spans are relabelled using the nearby-words rule.
  - IFSC codes are left as plain text, and the test set must not label them.

## D-006: Training dataset: nvidia/Nemotron-PII (replaces D-001)
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** D-001 relied on Hugging Face metadata, which said "cc-by-4.0". Reading the actual card showed that ai4privacy 500k was generated with Llama 3.1/3.3, so it carries Llama Community Licence terms:
  - any model trained on it must be named "Llama-..."
  - "Built with Llama" must be shown on every related page
  - the Llama licence files must be included
  - a disclaimer says commercial use may need written permission

  That is a poor fit for a gateway aimed at companies.
- **Options considered:**
  - **ai4privacy 500k** under the Llama terms: awkward naming, and commercial use is unclear.
  - **nvidia/Nemotron-PII**: CC BY 4.0. The card says "ready for commercial use". It has 200k synthetic documents (100k train / 100k test; an earlier version of this note said 100k, corrected after counting the files) across finance, healthcare and legal, 55+ entity types, and character spans.
  - **gretelai/synthetic_pii_finance_multilingual**: Apache 2.0, generated with Mistral models that have no usage restrictions. Its labels come from an automatic tool, so some items may be missed.
- **Decision:** Train on Nemotron-PII (English) plus our Gemini-generated Indian examples. Gretel finance is a backup, added only if some label is short of examples.
- **Why:** Its licence is clean for commercial use and the attribution is simple. It covers the domains we target, and its span format matches ours.
- **Consequences:**
  - Credit NVIDIA / Nemotron-PII (CC BY 4.0) in the README and the model card.
  - Map its 55+ labels to our 15.
  - **Lesson: always read the dataset card itself, not just the metadata.**

## D-007: Add a 16th label, OTHER_ID, and fix how Nemotron labels are mapped
- **Date:** 2026-12-08
- **Status:** accepted
- **Context:** Nemotron-PII has about 120k ID numbers that fit none of our 15 labels: SSN, national ID, tax ID, medical record and health-plan numbers, licences, customer and employee IDs, device IDs, VINs and usernames.
- **Options considered:**
  - **Add one catch-all OTHER_ID label.**
  - **Ignore them in training.** The model's behaviour on them would be unpredictable.
  - **Treat them as not sensitive.** This would teach the model to leak them.
- **Decision:**
  - **Labels:** PERSON, ORG, ADDRESS, PHONE, EMAIL, DOB, BANK_ACCOUNT, CARD_NUMBER, AADHAAR, PAN, UPI_ID, PASSPORT, IP_ADDRESS, API_KEY, PASSWORD, OTHER_ID.
  - The full mapping is in `data/label_map.md`. Main choices:
    - Adjacent first and last names merge into one PERSON.
    - City, state, county and postcode are ADDRESS only when they sit next to a street address (or postcode); otherwise they are not sensitive.
    - Coordinates are ADDRESS.
    - PIN and CVV are PASSWORD.
    - URLs and cookies are *ignored* in training (the model is taught neither way), because they are a mix of public websites and private tokens.
    - Bank routing codes and SWIFT codes are not sensitive, consistent with dropping IFSC.
    - Demographic labels (age, gender, religion and so on) and ordinary dates are not sensitive. They are not identifiers, and masking them would hurt answers.
- **Why:** In practice, leaking an ID number is the failure a privacy gateway can't afford. LLMs almost never need the real digits, so `Id_1` costs very little answer quality. One combined label keeps the model simple and gives it lots of training examples.
- **Consequences:**
  - The gateway masks OTHER_ID as `Id_N`.
  - Demographic data (religion, health conditions) is not masked. The README lists this as a limitation.
  - Any Nemotron label not listed in the mapping makes the conversion fail loudly; it is never silently dropped.

## D-008: How the rule detector decides
- **Date:** 2026-12-09
- **Status:** accepted
- **Context:** Rules must catch fixed-format data with very few false alarms, because a false alarm masks useful text.
- **Options considered:**
  - **Pure regex:** fast, but every 12-digit number looks like an Aadhaar.
  - **Regex plus checksums:** better. Random numbers still pass Verhoeff about 1 time in 10.
  - **Regex plus checksums plus context words:** the most precise.
- **Decision:**
  - **Checksums:** Luhn for cards and Verhoeff for Aadhaar.
  - **Aadhaar context:** a neatly grouped Aadhaar (4-4-4 with the same separator) needs no context; 12 plain digits need "Aadhaar"/"UID" nearby.
  - **Context words for other types:** passport, bank account and DOB need a context word just before them. Bank account is skipped next to "routing", "SWIFT" or "IFSC".
  - **Passwords:**
    - After ":" or "=", any value counts.
    - Otherwise, the value must contain a digit or symbol.
    - A trailing ".", "*" or ")" is trimmed.
  - **API keys:**
    - The pattern must end where the token ends, so we never mask only part of a key.
  - **Overlaps:** the longer match wins. On a tie, the priority order in `DETECTORS` decides (checksum-backed rules first).
- **Why:** On 3,000 Nemotron documents, these changes cut false hits a lot (bank account 180 → 2, Aadhaar 3 → 0, password 151 → 91) without losing real hits. Most of the remaining "false hits" are real items that Nemotron didn't label.
- **Consequences:**
  - Rules have low recall on Nemotron's synthetic cards and keys, which often fail Luhn or are generic strings. The model has to cover those.
  - Plain 12-digit Aadhaar numbers with no context are missed by rules.

## D-009: How we score detectors
- **Date:** 2026-12-09
- **Status:** accepted
- **Context:** Detectors must be compared fairly, and the main score must reflect privacy, not just label accuracy.
- **Options considered:**
  - Precision, recall and F1 only: the standard, but they punish a name masked as ORG just as hard as a name left visible.
  - Adding leak rates that ignore the label.
- **Decision:** Report both, per label and overall:
  - exact precision, recall and F1 (same start, end and label), plus partial-match versions (overlap with the same label)
  - **char_leak**: the share of sensitive non-space characters not covered by any predicted span
  - **item_leak**: the share of sensitive items with any character left visible
  - **doc_leak**: the share of documents where at least one item leaks. This is our headline privacy number.
  - **over_mask**: the share of normal characters that were masked, a proxy for lost usefulness
  - A metric with nothing to measure (for example, precision when there are no predictions) is shown as "-", never as 0.
- **Why:** The LLM sees only the masked text, so "was it hidden?" matters more than "was the label right?". A half-masked name still counts as leaked.
- **Consequences:** A detector that masks everything gets zero leaks, so leak rates must always be read next to precision and over_mask.

## D-010: How the test set is written, labelled and frozen
- **Date:** 2026-12-13
- **Status:** accepted
- **Context:** The 150-document test set (D-004) is the exam every detector is scored on. Its labels must be consistent, its character positions exact, and it must never change after it is checked.
- **Options considered:**
  - *How Claude writes the labels:*
    - typing character positions by hand: easy to get wrong by one character
    - inline tags in the text, turned into positions by a script: exact every time
  - *Which ID numbers count as OTHER_ID:*
    - every ID-like number (orders, invoices, tickets too): safest, but masks numbers the LLM often needs ("summarise ticket 48213")
    - only IDs that point to a person or their account (customer ID, policy number, employee ID…)
  - *How the user checks the labels:*
    - a browser page: point and click, but more to build
    - a terminal review tool with short commands: simple, and the plan already includes it
- **Decision:**
  - Claude drafts documents with inline tags written as `⟦LABEL|value⟧`. These brackets never appear in normal text or code, so they can't be confused with real content. A script turns them into plain text plus spans.
  - OTHER_ID covers IDs that point to a person or their account. IDs of an event or a document (order, invoice, ticket, transaction numbers) are not sensitive. This follows the same reasoning as IFSC in D-005.
  - Labelling rules are written down in `data/testset/GUIDELINES.md`.
  - A validator checks every document before it is saved: labels are real, spans are inside the text and don't overlap, values have no stray spaces or quotes, and fixed-format values are valid (Aadhaar passes Verhoeff, cards pass Luhn, and so on). Problems are reported, never skipped.
  - The user checks every document in a terminal review tool. Progress is saved after each document, so checking can stop and resume.
  - Once all 150 are checked, the file is committed and its SHA-256 hash is recorded. A test fails if the file ever changes.
- **Why:** Exact positions and written rules make the exam trustworthy. Freezing it makes every later score comparable.
- **Consequences:**
  - Order and ticket numbers that the rules or the model mask will count as over-masking.
  - Bias risk: Claude wrote the rules detector and also drafts the test set, so the drafts could favour formats the rules already know. To reduce this, drafts deliberately use varied formats, typos, odd spacing and look-alikes, and the user checks them.

## D-011: A masking switch for every label (extends D-005)
- **Date:** 2026-12-14
- **Status:** accepted
- **Context:** D-005 made masking ORG a setting (`mask_org`). The user asked that every label keep that option, because which types are worth hiding depends on who uses Veil: a hospital may want everything masked, while a team that asks about public bodies may want ORG left visible.
- **Options considered:**
  - Settings only for a few labels (ORG today): simple, but every new need means a code change.
  - A switch for every label, with defaults in one place: one consistent mechanism.
  - Also letting each request change the switches (for example a header like `X-Veil-Unmask: ORG`): flexible, but riskier, because any caller could turn masking off.
- **Decision:**
  - **Detection never changes.** Every label is always detected and scored. Switches only decide which detected items get replaced before the text goes to Gemini.
  - Every one of the 16 labels has a masking switch. **All are on by default.**
  - The switches are set in the gateway's configuration (an environment variable or config file) when the server starts. An unknown label name in the configuration stops the server with a clear error; it is never ignored.
  - Changing the switches per request is left out for now. It can be added later as an opt-in feature.
  - The gateway logs, at start-up, which labels are *not* being masked, so nobody turns one off by accident without noticing.
- **Why:** Masking everything is the safe default. Letting operators switch off specific labels covers real needs (public organisations, dates of birth in a birthday-reminder app) without touching code.
- **Consequences:**
  - The Day 3 masker reads the switches; tests must cover "label switched off → value passes through unchanged".
  - The Day 5 answer-quality test still compares ORG masking on and off, using the same mechanism.

## D-012: Test set frozen
- **Date:** 2026-12-14
- **Status:** accepted
- **Context:** All 150 drafted documents (D-004, D-010) were checked by the user in the review tool. The test set must now never change, so every later score is measured with the same ruler.
- **Options considered:**
  - Keep the reviewed file editable and fix mistakes as we find them: convenient, but old and new scores would no longer be comparable, and it invites quiet tuning towards the test set.
  - Freeze it: record a fingerprint and make the tests fail on any change.
- **Decision:**
  - The test set is `data/testset/test.jsonl`: 150 documents (25 per kind), 804 marked items. Its SHA-256 fingerprint is `1d6042536071f3d4de533f422b4d5bfb4d3c53ccd41f308380c66d6601171153`, stored in `data/testset/test.jsonl.sha256`.
  - `tests/test_frozen_testset.py` fails if a single byte changes. The review tool refuses to run once the test set exists.
  - Review notes, kept in `data/testset/review_notes.md`, were settled as follows:
    - **Money amounts stay unlabelled** (balances, prices, EMIs). An amount alone does not point to a person, and the LLM needs real numbers for sums and summaries. A rule-based MONEY label, switched off by default under D-011, is a possible later addition; it would need a new, separate test set rather than a change to this one.
    - **OTPs, PINs and CVVs stay under PASSWORD** (as in D-007). They look alike (short digit strings) and only context tells them apart, so separate labels would split few examples across three labels and make the model's job harder. The masked text still reads sensibly to the LLM.
  - Overlap check against Nemotron-PII (`scripts/check_overlap.py`, 200,000 documents): no copied documents; 4 test documents share only stock phrases ("I hereby declare that the above information is true", "we will never ask for your password", a browser user-agent string); 15 of 639 long values also appear in Nemotron, all common names, published test card numbers, the textbook IPv6 example address or obvious sequences. No unique value (Aadhaar numbers, keys, account numbers made for this set) appears.
- **Why:** A fixed exam is what makes the comparison between rules, Presidio, our model and Gemini fair.
- **Consequences:**
  - If a labelling mistake is found later, it is written down (in this file) and **not** fixed in place. A corrected version would be a new file with its own fingerprint, and all detectors would be re-scored on it.
  - The overlap check must be run again on the Gemini training data on Day 2.

## D-013: How the baselines are run (rules and Presidio)
- **Date:** 2026-12-14
- **Status:** accepted
- **Context:** Day 1 step 7 scores two existing approaches on the frozen test set (D-012), as the numbers our model must beat. Each choice below could make a baseline look better or worse than it really is.
- **Options considered:**
  - *Presidio exactly as shipped:* no Indian recognisers and no organisations, so it would look artificially weak on our data.
  - *Presidio set up as a team working on Indian data would reasonably do it:* its own Indian and UK recognisers switched on, organisations switched on, only entity types matching a Veil label requested.
  - *Presidio with a tuned score threshold:* fewer false alarms, but choosing the threshold by looking at test results would be tuning on the test set.
- **Decision:**
  - Presidio 2.2 with spaCy `en_core_web_lg`, configured as in the second option. The mapping is in `src/veil/baselines/presidio.py`: LOCATION → ADDRESS and DATE_TIME → DOB, because Presidio has no closer types (it cannot tell a birth date from any other date). It has no recogniser for UPI IDs, API keys or passwords.
  - No score threshold (Presidio's default of 0). When Presidio's results overlap, the highest score wins, then the longer span.
  - The rules detector runs exactly as built in step 4.
  - **Nothing is changed because of what the test results show.** The test set revealed one rules bug: a UPI ID followed by a full stop is not found. It is recorded here and will be fixed only with new examples that are not in the test set, and the change will be reported next to the scores.
  - Presidio and the spaCy model live in a separate `baselines` dependency group. They are used for local evaluation only; the server image will leave them out.
- **Why:** A baseline is only useful if it is a fair, reasonably configured version of what someone would really use.
- **Consequences:** Results are in `eval/results/` (scores plus every prediction), each tied to the test set's fingerprint. `scripts/evaluate.py --all` regenerates them.

## D-014: How the Indian training data is generated with Gemini
- **Date:** 2026-12-15
- **Status:** accepted
- **Context:** Nemotron-PII (D-006) has almost no Indian identifiers (Aadhaar, PAN, UPI) and few Indian names or addresses. Day 2 step 1 generates about 2,500 Indian documents with Gemini on the free tier. The test set was written by Claude (D-004), so a different model and prompt write the training data.
- **Options considered:**
  - *Ask Gemini for documents with inline `⟦LABEL|value⟧` tags* (chosen): the same format and validator as the test set, easy to check.
  - *Ask for JSON with character positions:* LLMs count characters badly, so many positions would be wrong.
  - *Trust Gemini's Aadhaar, PAN and card values:* LLMs rarely produce numbers that pass Verhoeff or Luhn, and tend to repeat the same few "example" values.
- **Decision:**
  - Model `gemini-3.5-flash` with thinking level LOW (`gemini-2.5-flash` is no longer offered to new accounts). Each request asks for 8 documents of one kind; a fixed seed per job picks 4 scenarios, 4 name backgrounds out of 22, a tone and 4 labels to include. One document per request has no personal data, only look-alikes that must stay untagged (order numbers, IFSC, amounts).
  - The prompt gives the same label definitions as the test-set guidelines, written in different words.
  - Every Aadhaar, PAN and card value is replaced with a fresh fake one that is valid by construction, in varied formats (spaces, dashes, none).
  - A document is **rejected, and counted with its reason**, if it fails the test-set validator, is shorter than 150 characters, repeats another document, or if the rules detector finds an untagged email, Aadhaar, PAN, card, UPI ID or IP address in it. The first sample showed Gemini leaving company addresses like `alerts@bank.com` untagged, while the test set tags them, so the prompt (version 2) now says so explicitly and this check catches the rest.
  - Free-tier safety: one request every 10 s at most, every reply cached to `data/cache/gemini_gen/<prompt version>/` as it arrives (atomic write), cached jobs skipped on restart, per-minute limits waited out, the daily limit stops the run with a plain message.
- **Why:** Checked, consistently labelled Indian examples are what Nemotron lacks; labels that disagree with the test set's rules would teach the model to leak.
- **Consequences:**
  - Values for the three replaced labels come from our generator, so the model learns their *shapes and contexts* from Gemini and their *digits* from us.
  - The rules-based rejection slightly favours documents the rules agree with. It is limited to the six formats where the rules are nearly always right.
  - The overlap check (D-012) is run against this data before training.
- **Update (2026-12-16):**
  - The free tier allows only about 20 `gemini-3.5-flash` requests a day (the overnight run stopped after 18), so the generator now uses **`gemini-3.5-flash-lite`** with **15 documents per request** (175 requests in all). Two of every 15 documents have no personal data.
  - Prompt version 3 produced caricatured documents (passwords in resumes, "Arrey yaar"), so it was rewritten (versions 4 and 5). It now insists on realism: personal data only where it appears in real life, no stereotyped phrases, real-world texture (headers, signatures, disclaimers), invented organisation names, and no placeholder-looking values. Each kind of document is nudged only towards the labels that really occur in it, in a style that suits it.
  - Gemini kept leaving email addresses in `From:`/`To:` lines untagged. Prompt version 5 says so explicitly; in addition, the build step **adds a missing EMAIL tag** found by the email rule instead of rejecting the document, and prints how many it added. Other untagged formats still cause rejection.
  - The dataset is built from prompt versions 2, 4 and 5 only (`BUILD_VERSIONS`). A `⟦LABEL:value⟧` slip is repaired to `⟦LABEL|value⟧` before parsing.
- **Update 2 (2026-12-16), after the full run:**
  - 197 replies (175 from prompt v5, 20 from v2, 2 from v4) gave 2,913 documents. The free tier never ran out for flash-lite; Google's servers occasionally answered "busy" (503), and the script retried.
  - Each document is now parsed on its own, so one broken tag (`⟦PERSON|name]`) loses only that document, not the whole reply of 15.
  - Missing **IP_ADDRESS** tags are now added like emails (the IP rule had precision 1.0 on the test set). Addresses that point to no one (`0.0.0.0`, `127.x`, `255.x` network masks) are left untagged everywhere.
  - Training documents containing an ID-type value (8+ characters, not a name, organisation or address) from the test set are dropped. Gemini reused the test set's account number `10293847561` in 31 documents.
  - Result: **2,703 documents kept, 210 rejected**, 420 tags added automatically (258 IP, 162 email). The overlap check against the test set finds no copied documents, only stock phrases ("do not share this OTP with anyone") and common names.
  - Nemotron also contains some test-set values (`10293847561` appears in 17 documents); the same filter is applied when building the training mix.

## D-015: The training mix and how labels become token tags
- **Date:** 2026-12-16
- **Status:** accepted
- **Context:** Day 2 step 2 turns the two labelled sources (Nemotron-PII, D-006; Gemini Indian data, D-014) into what DeBERTa-v3-small (D-002) trains on: tokens with one tag per token, plus a separate validation set.
- **Options considered:**
  - *Tagging scheme:* plain labels per token (cannot separate two names side by side) vs **BIO** (B = first token of an item, I = a later token, O = not sensitive).
  - *Sampling Nemotron:* all 200k documents (about 5x longer training, mostly names and emails) vs **a 40k sample favouring documents with rare labels**.
  - *Splitting:* a random split of the final mix (copies of a repeated document could land in both train and validation, and documents from one Gemini request are near-twins) vs **splitting first, by request for Gemini, and repeating afterwards**.
- **Decision:**
  - 33 tags: O plus B- and I- for each of the 16 labels (`src/veil/data/bio.py`). A token containing an item's first character gets B; any other token overlapping it gets I (also when a window starts mid-item); a token only partly inside still counts as inside, because masking slightly too much is safer than leaking. Special tokens and Nemotron's ignored ranges (URLs, cookies) get -100 and are not scored. Spaces the tokenizer attaches to the front of a token are trimmed before comparing.
  - Documents longer than 512 tokens are cut into windows that overlap by 128 tokens.
  - Nemotron: all 200k converted; 97 dropped for containing an ID value from the test set; 40,000 sampled with weight (1 / count of its rarest label)^0.5. Labels with spaces at the edge are trimmed.
  - Validation: 5% of the Nemotron sample (2,000) and 10% of the Gemini requests (269 documents; a larger share because Aadhaar, PAN and UPI are rare). Split before anything is repeated.
  - Gemini training documents are repeated 3 times.
  - Result: **train 45,302 documents (48,456 windows, 10.9 M tokens), validation 2,269.** Of 236,944 training items, 3 get no B tag; all three are labelling quirks in Nemotron (a label starting mid-word).
  - The mix lives in `data/mix/` (git-ignored); `scripts/build_mix.py` rebuilds it exactly (fixed seed).
- **Why:** Training is only as good as its labels; the alignment is where silent bugs would ruin it, so it is tested on tricky cases and by a round trip on real documents.
- **Consequences:** Passports come only from the Gemini data (Nemotron has no passport label), so PASSPORT has the fewest examples (282 in training). Indian validation scores are based on few items (9 to 46 for the Indian labels) and will be noisy.

## D-016: How the detector is trained on this Mac (pilot results)
- **Date:** 2026-12-16
- **Status:** accepted
- **Context:** Day 2 step 3: a 10-minute pilot to measure speed and check that training works before the full run (`scripts/train.py`).
- **What the pilot found, and the fixes:**
  1. **Loss became nan after one update.** Microsoft stores DeBERTa-v3-small's weights as 16-bit numbers, and Transformers 5 keeps the stored type. In 16 bits AdamW's safety constant (1e-8) rounds to 0, giving 0/0. Fix: load with `dtype=torch.float32`; the script refuses to train on anything else (D-002 already required fp32).
  2. **The Mac ran out of memory.** Batches of 16 windows of up to 512 tokens needed about 13 GB. Fix: windows of **256 tokens** (64 overlap; about 180 words of context, measured 50% faster than 512) and batches filled up to **4,096 tokens**.
  3. **Training slowed from 35 to 11 steps a minute.** Every batch had a different shape and the GPU memory cache kept growing. Fix: batch lengths are rounded to 64/128/192/256 with a fixed number of windows per length (only 8 batch shapes), and cached GPU memory is released every 100 steps.
- **Pilot result (189 steps, 3% of one pass, 10 minutes):** steady 21 steps a minute; training loss 3.24 → 0.20; **validation F1 0.806** (precision 0.77, recall 0.85). PERSON 0.91, PHONE 0.96, EMAIL 0.95, DOB 0.95, CARD 0.91. The Indian labels (AADHAAR, PAN, UPI_ID, PASSPORT) are still at 0: too few examples seen so far.
- **Decision for the full run:** AdamW, learning rate 5e-5 with 6% warm-up then a straight-line decrease to 0, weight decay 0.01, gradient clipping at 1.0, fp32 on MPS, **1 pass (epoch) over the training mix: 3,228 steps, about 2.6 hours** plus about 3.5 minutes per validation. Validation every 800 steps; the best checkpoint by validation F1 is kept.
- **Why one pass:** it fits the plan's 2–3 hours on this Mac; the Indian data is already repeated 3 times inside that pass. If the Indian labels are still weak afterwards, a second pass is the first thing to try.
- **Consequences:** Checkpoints (about 550 MB each) live in `models/checkpoints/` (git-ignored). The run can be resumed from `last` if it stops.
- **Full run result (2026-12-17):** 3,228 steps (1 pass). The run paused once: the Mac was on battery (9%), so it was stopped at the step-800 checkpoint and resumed on mains power. The first resume failed because `uv run` tried to re-check a package download while the Mac had no internet yet; `uv run --no-sync` skips that check. Validation F1: 0.940 (step 800) → 0.952 (1,600) → 0.959 (2,400) → **0.959 (3,200, best, kept)**; precision 0.945, recall 0.973. Recall on the Indian (Gemini) validation documents 0.917, on Nemotron 0.984. Per label: EMAIL 1.00, PHONE 0.99, CARD 0.99, IP 0.98, UPI 0.98, PERSON 0.98, PAN 0.97, BANK 0.97, DOB 0.97, OTHER_ID 0.96, ADDRESS 0.93, AADHAAR 0.93, PASSWORD 0.92, API_KEY 0.91, ORG 0.90, **PASSPORT 0.78** (fewest examples). The best checkpoint is `models/checkpoints/best` (547 MB, git-ignored).

## D-017: The combined detector (model + rules) and its first score on the frozen test set
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 2 step 5. The trained model (D-016) becomes a detector like the rules and Presidio, is combined with the rules as PLAN.md describes, and both are scored on the frozen test set (D-012).
- **Decision:**
  - `ModelDetector` (`src/veil/detector.py`): text → 256-token windows (64 overlap) → most likely tag per token → character spans; spans from overlapping windows are merged, longest first.
  - `combine(model, rules)`:
    1. A rule span confirmed by a checksum (Aadhaar: Verhoeff; card: Luhn) beats any span it **covers**, so the model's label for the same digits is replaced (e.g. BANK_ACCOUNT → AADHAAR).
    2. Otherwise all spans compete on length. A span that loses but sticks out past the winner stretches the winner. **The combination never hides less than either detector alone** (tested).
  - **Found through the test set, recorded openly:** the first version let a checksum span always win, so a card number found *inside* a UPI ID (`ccpay.5555555555554444@kestrel`) cut the model's correct, longer UPI span short and exposed the rest. That breaks a principle that holds without looking at any data (combining must never mask less), so it was fixed. Scores before the fix: combined doc_leak 0.260, UPI item leak 0.045. After: 0.253 and 0.000. No other change was made because of test-set results.
- **Results on the frozen test set (150 documents, 804 items):**

  | | rules | Presidio | model | **combined** |
  |---|---|---|---|---|
  | documents leaking at least one item | 0.840 | 0.740 | 0.253 | **0.253** |
  | items leaked | 0.653 | 0.294 | 0.067 | **0.066** |
  | normal text masked by mistake | 0.001 | 0.137 | 0.013 | **0.014** |
  | exact-match F1 | 0.510 | 0.413 | 0.826 | **0.847** |

- **What still leaks (53 items, 34 fully, 19 partly):** organisation names that look like ordinary words (`Kitebox Games`, `SBI`, `RBI`; 20 items), usernames and handles (`sidrao-dev`, `zqureshi`), short PINs and CVVs (`902`, `4821`), names in CAPITALS (`PRIYANKA DESHMUKH`) or single short names (`Kunal`, `Pappu`), foreign IBANs, a lower-case address.
- **Why the test-set score is lower than validation (F1 0.85 vs 0.96):** the validation documents were written in the same styles as the training data; the test set was written separately (D-004). The gap measures how well the skill transfers to new writing.
- **Consequences:** These weaknesses are noted, not fixed against the test set. Improving them would need new training data aimed at those *kinds* of text (capitals, handles, short codes), and any such change must be reported as having been guided by test-set errors.

## D-018: How values are replaced (stand-ins) and kept consistent
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 3 step 1, the masker (`src/veil/masking.py`). Detected values must be replaced before text goes to Gemini, in a way that (a) Gemini can still work with, (b) can be put back in the reply, (c) stays the same across the turns of a conversation although the gateway stores nothing.
- **Options considered:**
  - *One placeholder for everything* (`[REDACTED]`): the LLM cannot tell two people apart, and nothing can be put back.
  - *Numbered tags for everything* (`[CARD_1]`): clear, but the LLM no longer sees a card-shaped number, so a question like "is this card number valid?" stops making sense.
  - *Readable stand-ins for names, same-shape fakes for numbers* (chosen).
- **Decision:**
  - Name-like labels get `<Prefix>_<n>`: Person_1, Org_1, Address_1, DOB_1, API_KEY_1, PASSWORD_1, ID_1 (OTHER_ID).
  - Emails become `email<n>@example.com`, UPI IDs `upi<n>@okexample`, IP addresses addresses from the documentation ranges (192.0.2.x, 2001:db8::x).
  - Numbers keep their shape (length, spaces, dashes): cards keep their first (network) digit and pass Luhn; Aadhaar fakes pass Verhoeff; phones keep the country code and the first digit; PANs keep the holder-type letter; IBANs keep the country code. Every fake is made from a fixed seed per (label, n), **never from the real digits**, so it reveals nothing about the real value.
  - The same real value gets the same stand-in everywhere. Stand-ins are numbered by first appearance, going through the messages in order; because clients resend the whole conversation each turn, the numbering is the same every turn without any stored state.
  - **A value detected anywhere is hidden everywhere:** every other whole-word occurrence of a detected value (4+ characters) is masked too, even where the detector missed it. Values under 4 characters (PINs) are not swept, and a match inside a longer word, email or number (`9021` in `9021.50`) is skipped.
  - Switched-off labels (D-011, `VEIL_DONT_MASK=ORG,DOB`) are detected but left unchanged; an unknown label name is an error.
- **Known trade-off:** if a user literally types a stand-in such as "Person_1", it is not avoided (avoiding it would shift the numbering of earlier messages), so the reply may show a real name there.
- **Consequences:** The restorer must recognise stand-ins even when the LLM changes them a little (case, spacing, digits regrouped): Day 3 step 2.

## D-019: How real values are put back (the restorer)
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 3 step 2. LLMs rarely copy stand-ins exactly: they change case (`PERSON_1`), spacing (`Person 1`), escape underscores in Markdown (`Person\_1`), regroup numbers (`4385209177306412`) or drop a phone's country code.
- **Options considered:**
  - *Exact matching only:* misses many real replies, leaving stand-ins in the answer the user sees.
  - *Ask the LLM to keep stand-ins unchanged* (an instruction in the prompt): helps, but cannot be relied on, and changes the user's prompt.
  - *Tolerant matching* (chosen), with strict edges so it never matches inside other text.
- **Decision:**
  - Name-like stand-ins match in any case, with `_`, space, dash, an escaped `\_` or nothing before the number; the number must match exactly (`Person_1` never matches inside `Person_12`).
  - Number fakes match their letters and digits in order, with or without spaces, dashes, dots or the fake's own separators (such as `/`) in between; phones also match without the country code. The real value is put back in its original format.
  - Emails, UPI IDs and IP addresses match exactly, ignoring case.
  - One pass with one combined pattern, so a restored value is never scanned again.
  - Text that looks like a stand-in but matches nothing (an LLM inventing `Person_7`) is **left as it is and reported** (`RestoreReport.unknown`), never guessed. The gateway will log these.
- **Evidence:** a round-trip test masks 300 generated documents, rewrites the stand-ins the way LLMs do (case, spaces, number grouping) and checks the restored text equals the original exactly. Writing it found one gap (slashes inside account numbers), now covered.
- **Consequences:** Matching is per request, so a reply can only ever receive values from that request's own conversation.

## D-020: The gateway server (non-streaming)
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 3 step 3: Veil becomes a running service (`src/veil/server.py`, FastAPI + uvicorn) that apps reach by changing only their `base_url`.
- **Decision:**
  - `POST /v1/chat/completions` in OpenAI's format; `GET /health` (also lists unmasked labels).
  - Every text in every message is masked, in conversation order and with one shared mapping (D-018), including content given as a list of parts. Replies are restored (D-019), including tool-call arguments.
  - Veil calls Gemini's OpenAI-compatible endpoint with **its own** key (`GEMINI_API_KEY` from `.env`); `VEIL_UPSTREAM` can point it at another OpenAI-compatible LLM.
  - `VEIL_ACCESS_KEY`: if set, callers must send it as their API key; if not set, a warning is logged at start-up (fine on a laptop, required before deploying).
  - Errors stay visible: Gemini's own errors (429 quota, 400, ...) are passed on with their status and message; an unreachable LLM gives 502 with the reason; bad requests give 400; `stream: true` gives 501 until step 4.
  - Logs hold counts per label and invented stand-ins, never real values. `VEIL_LOG_MASKED=1` logs the masked text for local debugging only (anything the detector missed would appear there).
  - Response headers `x-veil-masked` and `x-veil-restored` say how many values were replaced and put back.
- **Evidence:** 12 tests with a fake detector and a fake Gemini (it never receives a real value; errors, access key, history, list content, switches). One real call with the official `openai` Python client (only `base_url` changed) to `gemini-3.5-flash-lite`: 6 values masked, the reply came back with 10 values restored, and the server log contains none of the real values.
- **Found in the real call:** Gemini wrote "card ending in 2351", the last 4 digits of the **fake** card; the restorer cannot map a fragment, so the user saw wrong digits. Options are discussed with the user before changing anything (keep the real last 4 digits in card/account fakes, which the test-set guidelines already treat as not sensitive, or leave it).

## D-021: Card and bank-account fakes keep the real last 4 digits (changes D-018)
- **Date:** 2026-12-18
- **Status:** accepted (chosen by the user)
- **Context:** In the first real call (D-020), Gemini wrote "card ending in 2351", the last 4 digits of the *fake* card. The restorer only puts back whole stand-ins, so the user saw wrong digits.
- **Options considered:**
  - *Keep the real last 4 digits in card and bank-account fakes:* replies that quote "ending in XXXX" are right. Gemini sees the real last 4 digits, which the test-set guidelines already treat as not sensitive on their own (banks print them on statements and receipts).
  - *Leave fakes fully fake:* nothing real reaches Gemini, but any "ending in XXXX" in a reply shows the fake's digits.
  - *Map fragments back in the restorer* (fake last 4 → real last 4): fragile; four digits can easily appear elsewhere in a reply.
- **Decision:** card and bank-account fakes keep the real last 4 digits; everything else stays random. Cards still keep the network digit and pass Luhn (one middle digit is chosen to make the checksum work). **Aadhaar stays fully fake**, because its last 4 digits are used for identity verification in India.
- **Evidence:** the same real request now gives "debit card ending in 5100" (the real card ends in 5100); Gemini received `5897 0203 5551 5100`. Tests check the last 4 are kept, Luhn still passes and Aadhaar is unaffected.
- **Consequences:** D-018's rule "fakes are never made from the real digits" now has this one exception.

## D-022: Streaming replies
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 3 step 4. With `stream: true`, the LLM sends its reply in pieces (Server-Sent Events: `data: {...}` lines, ending with `data: [DONE]`). A stand-in can be split across pieces (`Pers` + `on_12`), so pieces cannot be restored one by one.
- **Options considered:**
  - *Collect the whole reply, restore, then send it at once:* simple and correct, but the user waits for the full reply, which defeats streaming.
  - *Restore each piece on its own:* fast, but split stand-ins would reach the user unrestored.
  - *A holding buffer* (chosen): send everything except the last few characters, which could be the start of a stand-in.
- **Decision:**
  - `StreamRestorer` (`src/veil/masking.py`) holds back the last `2 × (longest stand-in) + 8` characters (enough for any written form, e.g. a separator between every digit); everything before is restored and sent. A match that crosses the cut moves the cut back to its start. One character of already-sent text is kept as context so the edge checks behave exactly as on the full text. At the end of the stream the rest is released.
  - The server forwards Gemini's own events with only `delta.content` changed; one restorer per choice. An LLM error before the first piece is returned as a normal error; a stream that breaks midway ends with an `error` event instead of stopping silently.
  - Not supported yet: restoring tool-call arguments in a *streamed* reply (passed on unrestored, with a warning in the log). Non-streamed tool calls are restored.
- **Evidence:** tests check that the streamed output equals restoring the full reply at every split into two pieces, character by character and with 300 random splits; that what has been sent is at every moment the beginning of the correct final text (so half a stand-in can never go out); and server tests with a fake streaming Gemini for piece sizes 1, 2, 3, 7 and 50, an error before streaming, and a broken stream. One real streaming call through the `openai` client: 4 pieces, first after about 1 s, 5 values restored, no stand-ins left.
- **Consequences:** The reply reaches the user a few dozen characters later than it would without Veil; with Gemini's large pieces the delay is barely noticeable.

## D-023: Gemini as a detector (the "just ask an LLM" baseline)
- **Date:** 2026-12-18
- **Status:** accepted
- **Context:** Day 3 step 5: the 4th competitor on the frozen test set. All test values are fake, so sending them to Gemini is allowed; asking an LLM to find values trains nothing, so the test set stays fair.
- **Decision:**
  - `src/veil/baselines/gemini.py`: `gemini-3.5-flash` (the strongest model the free tier allows for 15 requests a day), temperature 0, JSON output with a fixed schema. The prompt gives the same label definitions as the training-data generator (`veil.labels.LABEL_GUIDE`, moved there unchanged).
  - Gemini returns values, not positions (LLMs count characters badly); every whole occurrence of each value becomes a span. Values that do not occur in the text are counted (this run: 0).
  - 10 documents per request, one request every 10 s at most, replies cached per document fingerprint in `data/cache/gemini_detect/`, retries for per-minute limits and server errors, a plain stop on the daily limit. `evaluate.py --all` skips Gemini; `evaluate.py gemini` uses the cache.
- **Result (15 requests, about 40 s each, so about 4 s per document):** F1 **0.971**, items leaked **0.021**, documents leaking **0.093**, over-masking 0.005. It beats our combined detector (F1 0.847, items leaked 0.066, documents leaking 0.253) on every label; its weakest are OTHER_ID (F1 0.88) and ORG (0.90).
- **How to read this honestly:**
  - Gemini 3.5 Flash is a large general-purpose LLM; Google does not publish its size, but it is certainly far larger than DeBERTa-v3-small (141M weights). (An earlier version of this note said "many thousands of times larger", which we cannot support.)
  - The test set was written by an LLM (Claude). LLM-written text may be easier for another LLM than real human writing; this may flatter Gemini.
  - **It cannot replace Veil's detector:** to find what to hide from the LLM, it sends everything to the LLM first, which is exactly what Veil exists to prevent. It is also about 150 times slower per document (about 4 s vs about 25 ms) and limited to about 20 requests a day on the free tier.
  - What it does show: our small model leaves room for improvement (names in capitals, usernames, organisation names). A possible later step is to use an LLM as a "teacher" to label **new** text (never the test set) for more training data.

## D-024: The shipped model: ONNX, shrunk to int8
- **Date:** 2026-12-22
- **Status:** accepted, but the variant was replaced by D-027 (`int8-all` gave worse answers on x86)
- **Context:** Day 5 step 1. The trained model is 539 MB and needs PyTorch; the target server has 512 MB of memory.
- **Options considered (F1 on the validation set, 2,269 documents; `eval/results/quantization/`):**

  | | Size | F1 |
  |---|---|---|
  | ONNX, full size | 566 MB | 0.9590 |
  | int8, calculation layers only | 455 MB | 0.9591 |
  | int8, calculation layers only, one scale per row | 456 MB | 0.9586 |
  | **int8, also the word-piece table (`int8-all`)** | **160 MB** | **0.9590** |
  | int8, also the word-piece table, one scale per row | 161 MB | 0.9590 |
- **Decision:** `int8-all`: no measurable loss on validation, the smallest, and the simplest setting. The server uses it through `src/veil/onnx_detector.py` (ONNX Runtime and the small `tokenizers` library; no PyTorch, tested).
- **Frozen test set, run once after choosing:** F1 0.847 -> 0.836 (-1.1 points), items leaked 6.6% -> 7.1%, documents leaking 0.253 -> 0.267. That is at the edge of the plan's "within about 1 point". The variant was **not** changed in response: choosing by test score would be tuning on the test set.
- **Windows run one at a time:** int8 rounding depends on the largest values in a batch, so batched messages could be detected differently as a conversation grows, which would shift stand-ins (D-018).
- **A false alarm, for the record:** the first conversion check reported 217 different tags. The conversion was right; exporting had switched the original model back to training mode (dropout on), so the check compared against a noisy original. With that fixed, all 33,678 checked tokens agree.
- **Still to check:** all of this was measured on this Mac (ARM). int8 maths can round differently on x86, which Render uses; checked in the Docker step.

## D-025: Speed and memory, and loading the model straight from disk
- **Date:** 2026-12-22
- **Status:** accepted; the numbers below are for the first small model, D-027 has the shipped one's
- **Context:** Day 5 step 2. The target server has 512 MB of memory. `scripts/benchmark.py` runs the gateway code plus detector in a fresh process per version and masks 150 validation documents (median 743 characters) one after another; results in `eval/results/benchmark.json`.
- **Results (Apple M5, CPU only, on battery):**

  | | cores | loads in | typical (p50) | slow end (p95) | peak memory |
  |---|---|---|---|---|---|
  | PyTorch | all | 3.8 s | 34 ms | 96 ms | 1,153 MB (1,546 with a 19,000-character message) |
  | ONNX, full size | all | 0.6 s | 23 ms | 85 ms | 1,728 MB |
  | ONNX int8, loaded normally | all | 0.5 s | 22 ms | 84 ms | 615 MB |
  | **ONNX int8, mapped from disk** | all | 0.5 s | **22 ms** | **82 ms** | **458 MB** |
  | PyTorch | 1 | 3.8 s | 38 ms | 127 ms | 1,152 MB |
  | **ONNX int8, mapped from disk** | 1 | 0.5 s | **36 ms** | **138 ms** | **457 MB** |
- **Options considered to get under 512 MB:** fewer graph optimizations, no prepacking, no memory arena (each saved under 15 MB or raised the peak, and some changed the rounding); **ONNX Runtime's own `.ort` format, memory-mapped** (chosen).
- **Decision:** the server loads `models/onnx/int8-all/model.ort`, made by `quantize_onnx.py pack`, used straight from disk instead of being copied into memory. Results are identical: same spans on 600 of 600 validation documents, and the same predictions on the test set.
- **Consequences:**
  - The margin is thin: about 55 MB on this Mac. Whether it fits on the real server is **not proven yet**; the Docker step tests it on Linux/x86 with a hard 512 MB limit. If it does not fit, the tokenizer's vocabulary (about 150 MB) is the next thing to shrink.
  - Shrinking saved memory, not much time: int8 is about as fast as full-size ONNX here.

## D-026: The Docker image, and two problems it uncovered
- **Date:** 2026-12-22
- **Status:** accepted (problem 2 is solved in D-027)
- **The image:** `python:3.12-slim`, built for x86, two stages, runs as an ordinary user, no access log. `.dockerignore` excludes everything and lets back in only the source, the shrunk model and the package list, so `.env`, git history, data and logs cannot get in. `datasets` and `pandas` moved to the training group. Size: 225 MB to download, 772 MB unpacked.
- **Measured (x86 emulated on this Mac):** under a hard 512 MB limit with no swap, 41 requests peaked at **285 MB**, nothing was killed; callers without the access key get 401; the Gemini key is not in the final image.
- **Problem 1, fixed: some replies were not restored.** 19 of 200 messages with *real* model output did not come back exactly. The model sometimes marks part of a word, so `AULAKH` became `APerson_1KH`: part of the name leaked and the stand-in could not be restored. The Day 3 round-trip tests missed it because they used perfect hand-made labels. Now:
  - spans are stretched to whole words, stray edges trimmed and touching spans merged before masking;
  - number-like values that are very short (under 6 characters) or odd (line breaks, unusual symbols) get a readable stand-in (`PAN_1`) instead of a same-shape fake, which could match unrelated text;
  - numbers with brackets or double separators, such as `(587) 392-8755`, restore correctly.
  - Evidence: 0 of 200 failures with real output, 0 of 5,400 with randomly placed and badly cut spans.
- **Problem 2, solved in D-027: int8 gives different answers on x86.** On 32 short validation documents the spans were identical in only 20; F1 against the correct labels was 0.90 on the Mac and 0.87 in the emulated x86.

## D-027: One scale per small block, so the small model works on x86 too
- **Date:** 2026-12-23
- **Status:** accepted; replaces the `int8-all` variant of D-024
- **Context:** problem 2 of D-026. Render's servers are x86, so the Mac's score did not describe what users would get.
- **First theory, half right:** 8-bit multiplication overflows on x86 chips without the VNNI instructions. True: tested alone on the emulated chip, 100% of the results were wrong with 8-bit weights and 0% with 7-bit weights. But a 7-bit model still differed on 12 of 32 documents, so this was not the main cause.
- **Main cause:** `int8-all` also squeezes the numbers *flowing through* the model to 8 bits, with one scale per whole table. The likely mechanism is that a few very large values make the scale coarse for all the others. ONNX Runtime's optimized routine on Apple chips avoids most of this, so the Mac looked better than normal. Evidence, tags differing from the full-size model on 1,047 tokens (6 documents):

  | | Mac | x86 (emulated) |
  |---|---|---|
  | full size | 0 | 0 |
  | 7-bit, one scale per table | 15 (58 with optimizations off) | 52 |
  | **8-bit, one scale per block of 32 (`blocks-int8`)** | **4** | **3** |
  | same, multiplying in 32-bit decimals (`blocks-float`) | 1 | 1 |
- **Decision:** `blocks-int8` (ONNX Runtime's `MatMulNBits`). Both block versions score 0.9587 on validation (full size 0.9590) and both fit in memory; `blocks-int8` is the faster one on x86. On the 32 documents x86 and the Mac now agree on 30, with F1 0.892 and 0.894.
- **Frozen test set, run once after choosing:** F1 0.845 (full size 0.847, `int8-all` 0.836), items leaked 6.6%, documents leaking 0.260. The choice was made on validation and the x86 check, not on this score.
- **Cost: speed.** On the Mac 50 ms per typical document on all cores against 38 for `int8-all`, and 96 against 40 on one core. On the emulated chip about 2.4 times slower than the 7-bit model (16 s against 6.5 s per document, one core). Emulated times say nothing about real ones; the real speed is measured after deploying.
- **The image with this model:** 243 MB to download, 795 MB on disk. Under the 512 MB limit the whole container peaked at 260 MB (the process, counting model pages it maps from disk, at 378 MB); 12 of 12 messages were restored exactly; nothing was killed.
- **Lesson:** measure on the kind of chip that will run it. A score on the development machine can hide a problem.

## D-028: The demo page
- **Date:** 2026-12-26
- **Status:** accepted; design approved by the user after four sketches
- **What:** one page served by the gateway itself (`src/veil/web/`), plus one endpoint, `POST /demo/message` (`src/veil/demo.py`).
- **Look:** burgundy, blush and a little chartreuse. A curtain hangs over the message: real details beside it, stand-ins on it. Both versions share the same boxes, so words never move.
- **Plain HTML, CSS and JavaScript, no framework** (React and others were the alternative): one page does not need one, there is no build step, and there is less to learn.
- **The three examples are real** Veil + Gemini 3.5 Flash-Lite runs, saved in `examples.js` and labelled as saved, so they are instant and use no quota. The first draft of one message had a reference number with dashes that the detector missed; it was replaced by one it finds. The page states the miss rate (about 7 in 100).
- **The page needs no access key, so the endpoint guards the Gemini key itself:** 1,000 characters at most, a fixed model and instruction, a daily total of replies for everyone (`VEIL_DEMO_REPLIES`, **off by default**), 15 messages a day per visitor, and a short queue. When replies run out, masking still works and the page says why. Counts live in memory, so a restart resets them; Google's own free-tier limit is behind them. A visitor's address can be faked, so only the daily total really protects the quota.
- **The instruction tells Gemini to copy names, numbers and IDs exactly.** Without it, one test reply said "upi1 at okexample", which cannot be restored. The gateway (`/v1/chat/completions`) does **not** add this: it would change other people's prompts. Open question for later.
- **Privacy:** fonts are served by Veil, not Google; a content security policy lets the page load and call only Veil; text is never inserted as HTML; answers are not cached; logs hold counts only.
- **Found on the way:** the check for leftover stand-ins could log the first digits of a real number ("Aadhaar 3588"). Fixed in its own commit, with a test.

## D-029: The public demo runs on Vercel, not Render
- **Date:** 2026-12-26
- **Status:** accepted (chosen by the user); live since 2026-12-26 at https://veil-pyre.vercel.app
- **Options considered (free plans, checked in each company's documentation on this date):**

  | | Memory | Processor | When unused |
  |---|---|---|---|
  | Render | 512 MB | 0.1 of a core | sleeps after 15 minutes, about a minute to wake |
  | **Vercel** | 2 GB | 1 core, 4 hours of computing a month | starts again on the next visit |
  | Hugging Face Spaces | 16 GB | 2 cores | on paper the most generous; users report it was restricted in 2026 |
- **Why:** Veil runs its own model on every message. On a tenth of a core that would take seconds per message.
- **How:** `index.py` starts the server; `vercel.json` installs only the server's libraries (Vercel would otherwise install PyTorch, because our training tools are a default group); `.vercelignore` lets only the server's code through. Estimated size 375 MB of the 500 MB allowed.
- **The model** is attached to a GitHub release. `scripts/fetch_model.py` downloads it during the build and stops if its SHA-256 fingerprint differs from `models/model.json`.
- **Consequences:**
  - Vercel may run several copies at once, and each has its own daily counter. Google's free-tier limit is the hard stop, so billing must stay off on the Gemini key.
  - The public copy refuses to start without `VEIL_ACCESS_KEY`.
  - The Docker image stays: it is how other people run their own private copy.
- **Evidence:** a clean, read-only copy with only the uploaded files, installed with the same command, was ready in 4 s, used 379 MB and answered correctly (on the Mac, with a pretend Gemini).
- **Size:** the first build was refused. Vercel's 500 MB for Python only holds when Vercel chooses the install command; with ours the limit is 225 MB and Veil is 363 MB. `vercel.json` switches on Vercel's large functions option (a beta, up to 5 GB).
- **Measured on the live site:** 8 made-up messages, all hidden exactly as on the Mac (so the x86 fix of D-027 holds on a real x86 server) and all restored. Details hidden after 0.28 s typically (0.18 to 0.66), Gemini's whole answer after 1.4 s. The gateway refuses callers without the key. Not measured yet: the first visit after a long quiet time.
