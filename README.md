# Qwen4-35B-A3B-S at ~100+ tok/s on a DGX Spark (Omarchy)

One script that turns an NVIDIA DGX Spark (GB10) running [Omarchy](https://omarchy.org) into a fast, private,
OpenAI-compatible LLM server:

```bash
git clone https://github.com/metonymize-kripa/dgx-spark-omarchy-qwen4s.git && cd dgx-spark-omarchy-qwen4s
./setup.sh
```

You get [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) (a 35B mixture-of-experts model with 3B
active, trellis-compressed to ~2.7 bits per weight) served by vLLM on `http://127.0.0.1:8000/v1`, with
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative decoding and kernels tuned for the GB10.
It runs as a systemd user service that starts at login.

## Speed

Single-stream decode on the author's DGX Spark (`scripts/bench.py`, temperature 0, 512 tokens):

| Workload | Decode speed |
| --- | ---: |
| Prose / reasoning | ~100–115 tok/s |
| Code | ~140–185 tok/s |
| Math + code | up to ~208 tok/s |
| Stock vLLM + the model's plugin, no speculative decoding | ~57 tok/s |

Speculative decoding speed depends on the content: predictable text (code, math) accepts more draft tokens per step.
Verification is exact, so output quality is the same as without speculative decoding. Time to first token is under
0.1 s for short prompts. Context length is 64k tokens.

## Requirements

- NVIDIA DGX Spark (GB10, aarch64). Other GPUs aren't supported: the kernels and settings are tuned for SM121.
- Omarchy (or another Arch-based system with `pacman`), with the NVIDIA driver working: `nvidia-smi` shows the GB10.
- ~60 GB of free disk: ~25 GB of model weights plus a ~29 GB container image.
- ≥ 48 GiB of free memory when the server starts. Stop other LLM servers first; the server refuses to start otherwise.
- `sudo` rights, only if packages are missing or the GPU isn't set up for containers yet.

## What `setup.sh` does

Each step is skipped when it's already done, so re-running it is safe and fast.

1. Checks the machine: aarch64, a GB10 visible to `nvidia-smi`, not running as root.
2. Installs whichever of `podman`, `nvidia-container-toolkit`, `uv`, `curl` and `python` are missing (`pacman`).
3. Makes the GPU available to podman via CDI (`nvidia-ctk cdi generate`) if it isn't already.
4. Checks disk space.
5. Downloads the model and the DFlash2 drafter at pinned revisions into `~/.cache/huggingface/local/`.
6. Builds the `localhost/qwen4s-spark:latest` image on top of a pinned vLLM nightly, and checks that the GPU is
   visible inside a container.
7. Installs the `qwen4s-spark` podman quadlet (systemd user service) and its memory preflight check.
8. Starts the server, waits until it answers, then prints a speed test.

The first run takes a while: ~55 GB of downloads, then a few minutes of kernel and CUDA-graph compilation on the
first start. Later starts take about a minute.

Options:

| Flag | Effect |
| --- | --- |
| `--port N` | host port (default 8000) |
| `--bind ADDR` | host address (default `127.0.0.1`; `0.0.0.0` exposes the API on your LAN, **with no authentication**) |
| `--no-start` | install everything but don't start the server |
| `--skip-download` | don't contact Hugging Face; the models must already be present |
| `--rebuild` | rebuild the image even if it's up to date |
| `--yes` | don't ask for confirmation |

If your Hugging Face account needs a token, set `HF_TOKEN` first.
