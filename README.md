# Qwen4-35B-A3B-S at ~100+ tok/s on a DGX Spark (Omarchy)

One script that turns an NVIDIA DGX Spark (GB10) running [Omarchy](https://omarchy.org) into a fast, private,
OpenAI-compatible LLM server:

![Demo: five well-known prompts answered correctly at 180–260 tok/s, recorded in real time](docs/demo.gif)

```bash
git clone https://github.com/kkr-proverify/qwen4-vllm-200-tok-per-sec-on-dgx-spark.git && cd qwen4-vllm-200-tok-per-sec-on-dgx-spark
./setup.sh
```

**With a coding agent:** clone the repository and tell the agent (Claude Code, Codex, Cursor and others):

> Follow AGENTS.md in this repository to set up the server on this machine.

[AGENTS.md](AGENTS.md) tells it what to check first, which `sudo` commands to hand to you, how to run and watch
`setup.sh`, how to verify the speed, and what to report.

You get [Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) (a 35B mixture-of-experts model with 3B
active, trellis-compressed to ~2.7 bits per weight) served by vLLM on `http://127.0.0.1:8000/v1`, with
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative decoding and kernels tuned for the GB10.
It runs as a systemd user service that starts at login.

## Demo

Recorded in real time on the author's DGX Spark: five well-known prompts at temperature 0, each answer checked
automatically. They are GSM8K test problem #1, HumanEval/0 (the generated code is run against the official tests), the
letter-counting "strawberry" question, the "Sally's sisters" puzzle, and 2^100 mod 7. All five are correct, at
180–260 tok/s decode. These answers are short and predictable, so they accept more draft tokens than long prose
does (see Speed below). The same recording is in [docs/demo.mp4](docs/demo.mp4).

To record your own: `scripts/demo_record.py --out demo.json` (needs the server running), then
`uv run --with pillow scripts/demo_render.py demo.json demo.gif` (needs ffmpeg; use `.mp4` for a video file).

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

## Known limitations and risks

- **Only the GB10.** The kernels and settings target SM121. Other GPUs, even other Blackwell GPUs, aren't expected
  to work.
- **Tied to one nightly build.** `image/overlay/` replaces whole vLLM files from that exact build. If Docker Hub drops
  the pinned digest, the build fails, and porting means reapplying `patches/` to a newer nightly by hand.
- **One model server at a time.** It needs ≥ 48 GiB free and port 8000, and it starts at every login. Stop or disable
  other LLM servers, or pick another `--port`.
- **No authentication.** The API accepts any key. It's bound to `127.0.0.1` by default. `--bind 0.0.0.0` opens it to
  your whole network.
- **Thermal shutdowns** under sustained high-concurrency load have been seen on GB10 boxes (see the Thermal note).
- **Changes to your system:** `setup.sh` may install packages, writes `/etc/cdi/nvidia.yaml` (both with `sudo`),
  installs a systemd user unit, and uses ~55 GB of disk under `~/.cache` and the podman store.
- **Licensing:** the DFlash2 drafter states no license, and the `qwen4_s` plugin is assumed to be Apache-2.0 because
  it ships in an Apache-2.0 model repo (see Credits and license). Nothing from either is redistributed here except the
  modified plugin files in `image/overlay/`.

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

## Using it

Any OpenAI-compatible client works. Use base URL `http://127.0.0.1:8000/v1`, model `qwen4-35b-a3b-s`, and any API
key.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-s",
  "messages": [{"role": "user", "content": "Write a haiku about unified memory."}]
}'
```

- **Reasoning:** the model thinks before it answers. The thinking is returned separately in the `reasoning` field of
  the message (qwen3 reasoning parser), and `content` holds only the answer.
- **Tool calling:** OpenAI-style `tools` are supported (`qwen3_coder` parser, `tool_choice: "auto"`).
- **Concurrency:** up to 16 parallel requests.

## Operating

```bash
systemctl --user status qwen4s-spark      # state
journalctl --user -u qwen4s-spark -f      # logs
systemctl --user stop qwen4s-spark        # free the ~55 GB of memory it uses
systemctl --user start qwen4s-spark
scripts/bench.py                          # speed test
./uninstall.sh                            # remove the service (keeps image + models)
./uninstall.sh --purge                    # also delete the image and models
```

The service starts when you log in. To start it at boot without logging in, run `loginctl enable-linger`.

## What's in here

```
setup.sh                          the one-shot installer
DEPENDENCIES.md                   every dependency and the exact version tested
AGENTS.md                         step-by-step instructions for a coding agent (CLAUDE.md imports it)
uninstall.sh
quadlet/qwen4s-spark.container.in the systemd/podman service (vLLM flags live here)
scripts/preflight.sh              refuses to start with < 48 GiB free memory
scripts/bench.py                  stdlib-only single-stream decode benchmark
scripts/demo_record.py            runs five checked prompts and records the stream with timings
scripts/demo_render.py            renders a recording as a real-time MP4 (Pillow + ffmpeg)
docs/demo.gif, docs/demo.mp4      the demo; docs/demo.json is the recording both were rendered from
scripts/make-diffs.sh             regenerates patches/ from the base image and the plugin wheel
image/Containerfile               pinned vLLM nightly + the qwen4_s plugin + the changes below
image/patch_qwen4_s.py            load-speed fix applied to the plugin's package.py at build time
image/overlay/                    modified plugin and vLLM source files copied over the image
patches/                          unified diffs of image/overlay/ against the original files
```

`image/overlay/` replaces whole files, so `patches/` is where to read what actually changed. After editing the
overlay, run `scripts/make-diffs.sh` to refresh it. To port to a newer vLLM nightly, apply the vLLM diffs to that
nightly's files and resolve any conflicts.

The `qwen4_s` plugin wheel isn't in this repo. It ships with the model download (`vllm/` folder of the model repo), and
`setup.sh` checks its sha256 before building.

### Changes relative to stock vLLM and the plugin

**Serving setup:**

- DFlash2 drafter (5 layers, weights quantized to NVFP4 at load) proposing 7 tokens per step, with block
  verification.
- CUDA graphs captured for up to 16 requests (16 × 8 verify tokens = 128, the MoE kernel's pair-token tile), so both
  target and drafter run fully graph-captured.
- fp8 KV cache, fixed at 8 GiB (~330k tokens).

**GB10 (SM121) kernel work** (`image/overlay/`, all lossless):

- Trellis-dense layers and `lm_head` decoded on the fly into INT8 Tensor Core MMA, bit-exact (~228 GB/s on `lm_head`,
  close to the GB10's ~236 GB/s measured memory bandwidth).
- MoE expert GEMV kernels retuned for 48 SMs with zero register spills.
- The n-gram embedding lookup made CUDA-graph capturable, which removes graph breaks.
- Reduced 64k-token draft vocabulary head (FR-Spec style) for the drafter.
- SM121 CuTeDSL plans for the skinny GEMMs and hyper-connection mixes.
- Auxiliary hidden-state taps that feed DFlash2 without recomputation.

**Plugin fixes:**

- Compatibility with vLLM 0.35. The plugin was built for 0.34 (`image/overlay/qwen4_s/model.py`).
- **Startup went from 37 minutes to under 1 minute.** Copying tensors to the GPU straight from a safetensors mmap
  of an uncached file ran at a few MB/s on the GB10. Tensors are now copied into ordinary memory first
  (`image/patch_qwen4_s.py`).
- Correct drafter embedding for the model's built-in MTP head, not used by default (`image/overlay/qwen4_s/model.py`).

## Thermal note

GB10 boxes have been seen to power off hard under sustained high-concurrency load, most likely a thermal shutdown.
Normal interactive use is fine. For long batch jobs, keep concurrency at 4 or below and watch the headroom:

```bash
nvidia-smi --query-gpu=temperature.gpu.tlimit,clocks_event_reasons.hw_thermal_slowdown --format=csv -l 5
```

`temperature.gpu.tlimit` is degrees below the throttle limit. Back off when it gets into single digits.

## Troubleshooting

- **`nvidia.com/gpu=all` not found / unresolvable CDI device:** regenerate the spec with
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, especially after a driver update.
- **Preflight refuses to start (MemAvailable below 48 GiB):** another model server or a big job is holding memory.
  Check `podman ps` and `free -g`.
- **Port already in use:** another server is on 8000. Stop it, or run `./setup.sh --port 8001`.
- **Base image can't be pulled:** the vLLM image is a nightly pinned by digest, and old nightly digests can
  eventually disappear from Docker Hub. The overlay files replace whole vLLM source files, so they're tied to that exact
  build, and porting to a newer nightly means re-applying the changes. Please open an issue.
- **`setrlimit` / memlock error when the container starts:** the service runs rootless podman with
  `--ulimit memlock=-1`. If your setup refuses that, raise your user's memlock limit (for example
  `DefaultLimitMEMLOCK=infinity` in a drop-in under `/etc/systemd/user.conf.d/`, then log in again), or remove
  `--ulimit memlock=-1` from `~/.config/containers/systemd/qwen4s-spark.container` and run
  `systemctl --user daemon-reload`.
- **The server keeps restarting:** run `journalctl --user -u qwen4s-spark -n 200`.

When opening an issue, please include the output of `nvidia-smi`, `podman --version`,
`journalctl --user -u qwen4s-spark -n 200`, and `scripts/bench.py` if the server starts.

## Credits and license

- Model: [trymirai/Qwen4-35B-A3B-S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) (`vllm` branch), based on
  Qwen/Qwen4-35B-A3B, Apache-2.0
- Drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (no license stated on its model card; downloaded directly from Hugging Face, not redistributed here)
- Serving: [vLLM](https://github.com/vllm-project/vllm), Apache-2.0

This repository is Apache-2.0 (see `LICENSE`). The files in `image/overlay/` are modified versions of sources from
vLLM (Apache-2.0) and the `qwen4_s` plugin. Each carries a notice saying it was modified, and `patches/` shows the
changes. The plugin wheel has no license metadata of its own. It ships inside the model repository, whose license is
Apache-2.0, and is treated as Apache-2.0 here on that basis.
