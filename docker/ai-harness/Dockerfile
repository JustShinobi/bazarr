FROM node:22-bookworm-slim

ARG AGY_CLI_VERSION=1.6.7

ENV DEBIAN_FRONTEND=noninteractive \
    DISABLE_AUTOUPDATER=1 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    OPENCODE_DISABLE_AUTOUPDATE=1 \
    HOME=/tmp/harness-home \
    HARNESS_STATE_DIR=/tmp/harness-state \
    HARNESS_PORT=8195

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    python3 \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
        amd64) agy_arch=x64; agy_sha256=5b977614001ccb9463753b89073c78ad2a38cb1f28f411512f9f1764e8d7f597 ;; \
        arm64) agy_arch=arm64; agy_sha256=64e6b4a11b351e6b9a7bdd17763671cc0ed1bb49a439c2d0395d6057981b1200 ;; \
        *) echo "unsupported architecture for Antigravity CLI: ${TARGETARCH:-}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 --connect-timeout 20 \
        -o /tmp/agy_cli.tar.gz \
        "https://github.com/google-antigravity/antigravity-cli/releases/download/${AGY_CLI_VERSION}/agy_cli_linux_${agy_arch}.tar.gz"; \
    echo "${agy_sha256}  /tmp/agy_cli.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/agy_cli.tar.gz -C /tmp; \
    install -m 0755 /tmp/antigravity /usr/local/bin/agy; \
    rm -f /tmp/agy_cli.tar.gz /tmp/antigravity; \
    HOME=/tmp/agy-version-check /usr/local/bin/agy --version; \
    rm -rf /tmp/agy-version-check

RUN npm install -g --ignore-scripts \
    @anthropic-ai/claude-code@2.1.337 \
    @openai/codex@0.174.0 \
    @opencode/cli@2.4.5 \
    && node "$(npm root -g)/@anthropic-ai/claude-code/install.cjs" \
    && node "$(npm root -g)/@opencode/cli/postinstall.mjs" \
    && npm cache clean --force

WORKDIR /app
COPY --chmod=0555 server.py /app/server.py

RUN chmod 0555 /app

USER 1000:1000
EXPOSE 8195

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8195/health',timeout=3).status==200 else 1)"

ENTRYPOINT ["python3", "-I", "/app/server.py"]
