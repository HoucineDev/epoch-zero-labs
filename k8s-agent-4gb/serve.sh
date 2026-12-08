#!/usr/bin/env bash
# Serves one GGUF model with llama.cpp on http://127.0.0.1:8081 (OpenAI-compatible).
# Usage: ./serve.sh <file.gguf> [context size, default 8192] [GPU layers, default 99 = all]
set -euo pipefail
cd "$(dirname "$0")"
model="$1"; ctx="${2:-8192}"; layers="${3:-99}"
docker rm -f k8s-agent-llm >/dev/null 2>&1 || true
# LD_LIBRARY_PATH makes the host driver's libraries win over the newer ones bundled in the image.
# Without it, llama.cpp falls back to the CPU on NVIDIA driver 550.
docker run -d --name k8s-agent-llm --gpus all \
  -p 127.0.0.1:8081:8080 \
  -v "$PWD/models:/models:ro" \
  -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m "/models/$model" --n-gpu-layers "$layers" --ctx-size "$ctx" --jinja --host 0.0.0.0 --port 8080 >/dev/null
until curl -sf http://127.0.0.1:8081/health >/dev/null; do
  if [ "$(docker inspect -f '{{.State.Running}}' k8s-agent-llm)" != "true" ]; then
    echo "failed to load $model (ctx $ctx, layers $layers):" >&2
    docker logs k8s-agent-llm 2>&1 | grep -iE 'out of memory|failed' | head -3 >&2
    exit 1
  fi
  sleep 1
done
echo "ready: $model (ctx $ctx, layers $layers)"
