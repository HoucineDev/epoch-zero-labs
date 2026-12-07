#!/usr/bin/env bash
# Serves one GGUF model with llama.cpp on http://127.0.0.1:8081 (OpenAI-compatible).
# Usage: ./serve.sh Qwen3-4B-Q4_K_M.gguf
set -euo pipefail
cd "$(dirname "$0")"
docker rm -f k8s-agent-llm >/dev/null 2>&1 || true
# LD_LIBRARY_PATH makes the host driver's libraries win over the newer ones bundled in the image.
# Without it, llama.cpp falls back to the CPU on NVIDIA driver 550.
docker run -d --name k8s-agent-llm --gpus all \
  -p 127.0.0.1:8081:8080 \
  -v "$PWD/models:/models:ro" \
  -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64 \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m "/models/$1" --n-gpu-layers 99 --ctx-size 8192 --jinja --host 0.0.0.0 --port 8080 >/dev/null
until curl -sf http://127.0.0.1:8081/health >/dev/null; do sleep 1; done
echo "ready: $1"
