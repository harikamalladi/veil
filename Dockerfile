# The Veil gateway in one image: Python, the server's own libraries and the shrunk model (D-026).
# No PyTorch, no training code, no keys: GEMINI_API_KEY is given when the container starts, never at build time.
#
# Build:  docker build --platform linux/amd64 -t veil .
# Run:    docker run --rm -p 8000:8000 --env-file .env -e VEIL_ACCESS_KEY=choose-one veil

# ---- stage 1: install the libraries (uv itself is not needed in the final image)
FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv==0.13.13
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
# Exactly the versions in uv.lock, without the dev, training and baseline groups.
RUN uv sync --frozen --no-default-groups --no-install-project --no-cache

# ---- stage 2: the image that runs
FROM python:3.12-slim
WORKDIR /app
# Run as an ordinary user, not as administrator, so a break-in could do less.
RUN useradd --system --uid 10001 veil
COPY --from=build /app/.venv ./.venv
COPY models/onnx/blocks-int8 ./models/onnx/blocks-int8
COPY src ./src
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8000
USER veil
EXPOSE 8000
# --no-access-log: callers' network addresses are not logged. Hosts such as Render choose the port through PORT.
CMD ["sh", "-c", "exec uvicorn veil.server:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
