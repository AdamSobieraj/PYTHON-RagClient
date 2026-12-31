# PYTHON-RagClient — RAG client (LangGraph ReAct over an MCP knowledge-base server)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# Refresh base OS packages to the latest bookworm-security revisions. This
# clears the fixed HIGH/CRITICAL CVEs Trivy reports for the base image
# (openssl, zlib, zstd, perl, gnutls, util-linux, shadow-utils). Runs as
# root, before USER app.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# The base `uv` image ships pip, which carries its own CVE and vendors an
# outdated setuptools inside `pip/_vendor/` — both show up in Trivy's image
# scan. This client installs its dependencies with `uv` and never invokes
# pip at runtime, so pip is dead weight here. Upgrading pip in place would
# NOT clear it (the stale `pip/_vendor` tree survives self-upgrade); removing
# pip entirely drops both findings in one step. Runs as root, before `USER app`.
RUN sp=$(python -c 'import site; print(site.getsitepackages()[0])') \
    && rm -rf "$sp/pip" \
    && find "$sp" -maxdepth 1 -name 'pip-*.dist-info' -exec rm -rf {} + \
    && rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.12

# Install local CA certificates (homelab LLM / MCP / Postgres)
COPY root-ca.pem /usr/local/share/ca-certificates/localca.crt
RUN update-ca-certificates

ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    CERTINFO=/etc/ssl/certs/ca-certificates.crt \
    AWS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app

# Non-root user with fixed UID/GID 1000
RUN groupadd -g 1000 app && useradd -m -s /bin/sh -u 1000 -g 1000 app
RUN mkdir -p /home/app/.cache/uv && chown -R app:app /app /home/app

USER app

# uv: use system python, prefer cache, copy from cache (mounted volume)
ENV UV_PYTHON_PREFERENCE=only-system \
    UV_SYSTEM_PYTHON=true \
    UV_COMPILE_BYTECODE=1 \
    UV_NATIVE_TLS=true \
    UV_LINK_MODE=copy

# Layer 1: dependencies (resolved from pyproject.toml)
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --no-install-project --no-dev --no-editable

# Layer 2: source code + install project
COPY --chown=app:app . /app
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --no-install-project --no-dev --no-editable

# Clean bytecode from venv
RUN find /app/.venv -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true \
    && find /app/.venv -type f -name '*.pyc' -delete 2>/dev/null || true \
    && find /app/.venv -type f -name '*.pyo' -delete 2>/dev/null || true

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1

# RAG client: interactive chat loop that calls the MCP server (PYTHON-RagMcpServer).
# Run with `docker run -it` for the interactive REPL. Connects to the MCP server
# at http://localhost:8011 by default (adjust in rag_client/client.py or co-locate).
CMD ["python", "-m", "rag_client"]
