"""Where Vercel starts Veil (D-029). On your own computer, use `uvicorn veil.server:app` instead."""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from veil.server import create_app  # noqa: E402  (src has to be on the path first)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# This copy is open to the whole internet: without a key, anyone could use /v1/chat/completions and your Gemini quota.
if not os.environ.get("VEIL_ACCESS_KEY"):
    raise RuntimeError("VEIL_ACCESS_KEY is not set: add it under Settings > Environment Variables on Vercel")

app = create_app()
