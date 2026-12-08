# A Kubernetes agent on a 4 GB GPU

Code and raw results for the Epoch Zero article of the same name.

A small agent answers questions about a Kubernetes cluster by calling one read-only `kubectl` tool. The question is how well models that fit on a 4 GB laptop GPU can do this.

## Hardware and versions

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop, 4 GB, driver 550.163.01 |
| CPU | AMD Ryzen 7 4800H |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda`, build 12429 (commit `9fba51d2c`) |
| kind / Kubernetes | 0.24.0 / v1.31.0 |
| Python | 3, standard library only |

## Files

| File | What it is |
|---|---|
| `agent.py` | The agent: one tool, one loop, an allow-list of read-only kubectl verbs |
| `evaluate.py` | Six questions with checkable answers, run several times per model |
| `scenario.yaml` | The test workloads: one healthy deployment and three broken ones |
| `serve.sh` | Starts a model with llama.cpp on the GPU |
| `colab_server.ipynb` | Serves a larger model on a Colab GPU through a temporary tunnel |
| `results/` | One JSON file per model and mode, one row per run, with every command and answer |

## Repeat the run

```bash
# 1. Cluster and workloads
kind create cluster --name ez-agent --kubeconfig ./kubeconfig
kubectl --kubeconfig ./kubeconfig apply -f scenario.yaml

# 2. Models (not stored in this repository)
mkdir -p models
curl -L -o models/Qwen3-4B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf

# 3. Serve: file, context size, GPU layers
./serve.sh Qwen3-4B-Q4_K_M.gguf 8192 99

# 4. One question
KUBECONFIG=./kubeconfig python3 agent.py "Why is the reports pod in the shop namespace not running?"

# 5. The full evaluation: label, URL, kubeconfig, runs per question, output file
python3 evaluate.py qwen3-4b-think http://127.0.0.1:8081 ./kubeconfig 5 results/qwen3-4b-think.json
LLM_NO_THINK=1 python3 evaluate.py qwen3-4b-nothink http://127.0.0.1:8081 ./kubeconfig 5 results/qwen3-4b-nothink.json
```

`serve.sh` sets `LD_LIBRARY_PATH` so that llama.cpp uses the host's driver libraries. On NVIDIA driver 550 the image otherwise falls back to the CPU without saying so.

The other models are `Qwen/Qwen3-0.6B-GGUF` (`Qwen3-0.6B-Q8_0.gguf`) and `Qwen/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q8_0.gguf`).

## Notes on the results

- `correct` is a keyword check against the known state of the cluster, defined in `evaluate.py`. After reading the answers, two checks were tightened and all files were rescored with `python3 evaluate.py --rescore results/*.json`.
- `vram_mib` is the whole GPU as reported by `nvidia-smi`, including 9 MiB in use before any model was loaded.
- The idea of a kubectl agent comes from chapter 3 of *Design Multi-Agent AI Systems Using MCP and A2A* by Gigi Sayfan (Packt, 2026), which builds one on a hosted model. The code here was written from scratch for local models.
