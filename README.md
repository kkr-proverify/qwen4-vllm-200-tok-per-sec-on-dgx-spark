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

## Dependencies

Everything that's downloaded is pinned, so a re-run gets exactly the same bits. The host packages and the NVIDIA driver
are **not** pinned, which makes them the likeliest cause when a reproduction fails. **[DEPENDENCIES.md](DEPENDENCIES.md)**
lists every dependency with the exact version it was tested on, and commands to compare your machine with it.

| Dependency | Source | Pinned to |
| --- | --- | --- |
| vLLM container image | Docker Hub `vllm/vllm-openai` | `cu135-nightly-3d7020db2…`, digest `sha256:20bfd4b1ecb0…` (in `setup.sh`) |
| Model weights | Hugging Face [`trymirai/Qwen4-35B-A3B-S`](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) | revision `02ae71c934cb` (`vllm` branch) |
| `qwen4_s` vLLM plugin | wheel inside the model repo (`vllm/`) | `qwen4_s-0.1.0`, checked by sha256 |
| DFlash2 drafter | Hugging Face [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | revision `cb9d9b218715` |
| `hf` download CLI | PyPI `huggingface_hub`, run with `uvx` | `2.6.0` |
| Host packages | `pacman` | **not pinned**: `podman`, `nvidia-container-toolkit`, `uv`, `curl`, `python` |
| NVIDIA driver | your system | **not pinned, not installed by `setup.sh`**: tested with 620.73.04 |

Inside the image: vLLM 0.35.0rc1.dev111, PyTorch 2.16.0 nightly (CUDA 13.5), Python 3.14. All of these are
pre-release builds.

**Tested on:** DGX Spark (GB10) with NVIDIA driver 620.73.04, Linux 7.3.6, Omarchy 4.6.0rc3, podman 6.2.1 (rootless),
nvidia-container-toolkit 1.20.2. The image is built for CUDA 13.5, which needs a recent driver. The minimum version hasn't
been tested. If the GPU check in step 6 fails and your driver is older than the one above, update it first.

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
