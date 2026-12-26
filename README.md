# Veil

**Tell AI everything, except who you are.**

Veil sits between your app and an LLM. It swaps private details for stand-ins before a message leaves, and puts the real ones back in the answer.

**[Try the live demo](https://veil-pyre.vercel.app)** (please use made-up details)

[![The Veil demo page: a curtain hangs over a message, turning real details into stand-ins](docs/demo.png)](https://veil-pyre.vercel.app)

## What it does

| | |
|---|---|
| **You write** | I'm **Meera Nair**. Tell **Rohith Kumar** I've sent the rent to **rohith.kumar@oksbi**. |
| **Gemini gets** | I'm `Person_1`. Tell `Person_2` I've sent the rent to `upi1@okexample`. |
| **Gemini answers** | Hi `Person_2`, the rent is in `upi1@okexample`. Thanks, `Person_1` |
| **You read** | Hi **Rohith Kumar**, the rent is in **rohith.kumar@oksbi**. Thanks, **Meera Nair** |

It knows 16 kinds of detail: names, companies, addresses, phone numbers, emails, dates of birth, bank accounts, card numbers, Aadhaar, PAN, UPI IDs, passports, IP addresses, API keys, passwords and other ID numbers. Each can be switched off.

## How it works

```mermaid
flowchart LR
    A[Your app] -->|real details| B[Find]
    subgraph Veil
        B --> C[Swap for stand-ins]
        E[Put real details back]
    end
    C -->|stand-ins only| D[Gemini]
    D -->|stand-ins only| E
    E -->|real details| A
```

1. **Find.** A small language model (DeBERTa-v3-small, fine-tuned for this project) reads the message inside Veil. Rules with checksums back it up for formats such as cards, Aadhaar and PAN.
2. **Swap.** Names become `Person_1`. Numbers become fakes of the same shape, so the text still makes sense. The same person keeps the same stand-in through a whole chat.
3. **Put back.** Real values return to the answer, also while it streams, and also when the LLM writes `person 1` instead of `Person_1`.

Veil speaks OpenAI's API format, so an app that already uses it only needs a new address and key.

## Results

150 hand-checked documents with 804 private details, never used for training or tuning:

| | Rules only | [Presidio](https://github.com/microsoft/presidio) | **Veil** |
|---|---|---|---|
| Private details that got through | 65.3% | 29.4% | **6.6%** |
| Documents with at least one leak | 84% | 74% | **26%** |
| Ordinary text hidden by mistake | 0.1% | 13.7% | **1.4%** |
| F1, exact match | 0.51 | 0.41 | **0.85** |

These are the scores of the version that runs live: 166 MB, no PyTorch. On the live site, details are typically hidden in about 0.3 seconds. The [full comparison](eval/results/compare.md) has every label, Gemini as a reference, and the caveats.

## What it does and doesn't protect

**It protects** what reaches the LLM. The LLM sees stand-ins in place of the details Veil finds.

**It does not protect against:**
- **Details it misses:** about 7 in 100 on our test. Company names, passwords and reference numbers are the hardest. Treat it as strong protection, not a guarantee.
- **Whoever runs the server.** Veil has to see the real text to hide it, and a hosted copy can't prove which code it runs. For real data, run your own copy.
- **What a message gives away by its meaning,** such as "the mayor of a small town", or health and religion, which are not masked.
- **Anything that isn't message text.** Images, files and tool definitions are passed on as they are.
- **The last four digits** of cards and bank accounts. They stay real so that "the card ending 4242" still makes sense.

**What is stored:** nothing. The list of swaps lasts for one request. Veil's logs hold counts ("masked 3 values"), not your text. A hosting company may keep its own request logs.

**Other limits:** the test set was written by an LLM and checked by hand, so scores on real human writing may be lower. The model was trained on English text only. Arguments of streamed tool calls are not restored yet.

## Run your own copy

You need [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com).

```bash
git clone https://github.com/harikamalladi/veil.git
cd veil
python3 scripts/fetch_model.py     # downloads the model (166 MB) and checks its fingerprint
cp .env.example .env               # then put your Gemini key in .env
uv sync --no-default-groups        # only what the server needs
uv run --no-sync uvicorn veil.server:app --port 8000
```

The demo page is now at http://127.0.0.1:8000. In your app, change the address:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "I'm Meera Nair. Write a one-line leave request."}],
)
print(reply.choices[0].message.content)
```

Optional settings, in `.env`:

| Setting | What it does |
|---|---|
| `VEIL_ACCESS_KEY` | callers must send this as their API key; set it on any server others can reach |
| `VEIL_DONT_MASK` | kinds to leave alone, for example `ORG,DOB` |
| `VEIL_DEMO_REPLIES` | live Gemini replies a day on the demo page (off by default) |

**With Docker:** clone the project, fetch the model and fill in `.env` as above, then:

```bash
docker build -t veil .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env veil
```

**Online:** [DEPLOY.md](DEPLOY.md) explains putting it on Vercel, step by step.

## How it was built

- **Training data:** 40,000 documents from Nemotron-PII, plus 2,703 made-up Indian ones.
- **Shrinking:** the trained model went from 566 MB to 166 MB with almost no loss (F1 0.847 to 0.845).
- **A bug worth reading about:** the first small model was fine on a Mac but less accurate on server chips. [D-027](DECISIONS.md) tells how it was found and fixed.
- Every choice, including the wrong turns, is in [DECISIONS.md](DECISIONS.md).

| Folder | |
|---|---|
| `src/veil/` | the server: detection, masking, restoring, demo page |
| `scripts/` | data, training, shrinking, evaluation |
| `data/testset/` | the frozen test set |
| `eval/results/` | every score |
| `tests/` | run them with `uv sync`, then `uv run pytest` |

All personal data in this project is made up, including the keys that look real.

## Licence

The code is under the [MIT licence](LICENSE): use it, change it and share it, also commercially, as long as you keep the copyright notice.

## Credits

- Training data: [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), relabelled for this project, plus made-up Indian documents written with Gemini ([Google's terms](https://ai.google.dev/gemini-api/terms) cover how those may be used)
- Base model: [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small) by Microsoft, MIT
- Fonts: Rozha One and Schibsted Grotesk, SIL Open Font License

Made by [Harika Malladi](https://github.com/harikamalladi).
