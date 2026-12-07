# Dependencies

This setup has four layers of dependencies. The downloads (container image, model weights, plugin wheel, download
tool) are pinned, so every machine gets the same bits. The **host layer is not pinned**: `pacman` installs whatever
version is current, and the NVIDIA driver is whatever you have. If a reproduction fails, the host layer is the first
place to look.

Every version below was read from the author's working machine on 2026-12-06. "Tested" means this exact version
served the model at the speeds in the README. Nothing older or newer has been tried.

| Layer | Pinned? | Section |
| --- | --- | --- |
| Hardware | n/a (must be GB10) | [1. Hardware](#1-hardware) |
| Host software | **no** | [2. Host software](#2-host-software-not-pinned) |
| Container image | yes (digest) | [3. Container image](#3-container-image-pinned-by-digest) |
| Models + `hf` CLI | yes (revision / sha256 / version) | [4. Models and download tool](#4-models-and-download-tool-pinned) |

## 1. Hardware

| Item | Tested | Notes |
| --- | --- | --- |
| Machine | NVIDIA DGX Spark | |
| GPU | NVIDIA GB10, compute capability 12.1 (SM121) | The kernels and tuning target SM121 and its 48 SMs. Other GPUs are not expected to work. |
| CPU architecture | aarch64 (20 cores) | `setup.sh` refuses any other architecture. |
| Memory | 128 GB unified (119 GiB visible to Linux) | CPU and GPU share it. The server needs **≥ 48 GiB free when it starts** and uses about 55 GB while it runs. |
| Disk | ~60 GB free | ~25 GB of models plus a ~29 GB image. |

## 2. Host software (not pinned)

| Component | Why it's needed | Tested version | Installed by `setup.sh`? |
| --- | --- | --- | --- |
| NVIDIA driver | GPU access. The image ships CUDA 13.5 user-space libraries, which need a recent enough driver. | 620.73.04 | **No.** Install it first; `nvidia-smi` must show the GB10. The minimum working version is unknown. |
| Linux kernel | | 7.3.6-22-omarchy | No |
| Omarchy (Arch-based) | `pacman` for packages | 4.6.0rc3 | No. Other Arch-based systems should work; other distributions need the packages installed by hand. |
| systemd | user services, `loginctl` | 262.2 | No |
| podman | runs the container, rootless | 6.2.1 | Yes (`pacman -S podman`) |
| quadlet generator | turns `quadlet/qwen4s-spark.container.in` into a systemd unit; expected at `/usr/lib/systemd/system-generators/podman-system-generator` | ships with podman 6.2.1 | Yes, with podman |
| crun | OCI runtime | 1.31 | Yes, pulled in by podman |
| conmon | container monitor | 2.2.1 | Yes, pulled in by podman |
| netavark, aardvark-dns | container networking | 2.1.0 | Yes, pulled in by podman |
| passt (`pasta`) | rootless port forwarding for `PublishPort` | 2026_10_02 | Yes, pulled in by podman |
| nvidia-container-toolkit (+ libnvidia-container) | `nvidia-ctk cdi generate`: exposes the GPU to podman as the CDI device `nvidia.com/gpu=all` | 1.20.2 | Yes (`pacman`); `setup.sh` also writes `/etc/cdi/nvidia.yaml` |
| uv | runs the pinned `hf` download CLI (see section 4) | 0.13.12 | Yes |
| curl | waits for the server's health endpoint | 8.23.0 | Yes |
| python 3 | `scripts/bench.py` (standard library only) | 3.14.10 | Yes |
| iproute2 (`ss`) | checks that the port is free | 7.3.0 | No (part of the base system) |

Host settings the author's machine has, and that might matter:

- **Rootless podman** with the `overlay` storage driver, cgroup v2, `crun` and `netavark`
  (`podman info --format '{{.Store.GraphDriverName}} {{.Host.CgroupsVersion}} {{.Host.OCIRuntime.Name}} {{.Host.NetworkBackend}}'`).
- **`$HOME` on btrfs with zstd compression.** The model-loading fix in `image/patch_qwen4_s.py` was found on this
  filesystem: copying straight from an mmap of an uncached compressed file to the GPU ran at a few MB/s. Other
  filesystems should load at least as fast.
- **memlock limit 8 MiB.** The service passes `--ulimit memlock=-1`, but rootless podman can't raise the limit
  above the user's hard limit, so the container also runs with 8 MiB. The server works with that, so unlimited
  memlock is **not** required.

## 3. Container image (pinned by digest)

| Item | Value |
| --- | --- |
| Base image | `docker.io/vllm/vllm-openai:cu135-nightly-3d7020db2ea8e435eee38150c48bb758d9e34749` |
| Digest (what `setup.sh` actually pulls) | `sha256:20bfd4b1ecb07c671801cf648ab21bd54a169b478c53eaa43726db7d562cef7f` |
| Built | 2026-12-03, arm64, Ubuntu 24.04.5 |
| vLLM | 0.35.0rc1.dev111+g3d7020db2 (commit `3d7020db2ea8e435eee38150c48bb758d9e34749`) |
| Python | 3.14.10 |
| PyTorch | 2.16.0.dev20261116+cu135 (nightly) |
| CUDA / cuDNN | 13.5.0 / 9.27.0 |
| Triton | 3.9.0+gitb7ddcf86 |
| FlashInfer | 0.7.6 |
| CUTLASS DSL (CuTeDSL) | nvidia-cutlass-dsl 4.8.0 |
| NCCL | 2.32.3 |
| transformers / safetensors / huggingface-hub | 5.24.1 / 0.8.0 / 2.5.0 |

Several of these are pre-release builds. The digest is the real pin: `image/overlay/` replaces whole source files of
this exact vLLM build, so a different nightly needs the changes in `patches/` re-applied by hand. Docker Hub can
eventually delete old nightly digests. If the pull fails, that has happened.

Added on top of the base image (`image/Containerfile`):

- The `qwen4_s` 0.1.0 plugin wheel, installed with `pip install --no-deps`. Its metadata asks for `vllm==0.34.0` and
  `safetensors`. The vLLM requirement is deliberately ignored (the image's 0.35 nightly is used, with the
  compatibility fixes in `image/overlay/qwen4_s/model.py`), and safetensors is already in the image.
- The modified files in `image/overlay/` and the load-speed fix in `image/patch_qwen4_s.py`.
- The plugin's CUDA kernels (`kernels.cu`) are compiled at runtime with PyTorch's NVRTC, inside the container. No
  CUDA toolkit is needed on the host. Compiled kernels, Triton and FlashInfer caches persist in `~/.cache/vllm`,
  `~/.cache/triton` and `~/.cache/flashinfer`.

## 4. Models and download tool (pinned)

| Item | Pin | Size on disk | Location |
| --- | --- | --- | --- |
| [`trymirai/Qwen4-35B-A3B-S`](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) | revision `02ae71c934cb3d0c5a8a946a8e73552c99681a18` (the `vllm` branch) | ~24 GB | `~/.cache/huggingface/local/Qwen4-35B-A3B-S` |
| `qwen4_s-0.1.0-py3-none-any.whl` (inside the model repo, `vllm/`) | sha256 `f505c5635a8a97dc15fc1cf875b58e9d963ee4d9549f0d4026aae8d10d646560` | 25 KB | `…/Qwen4-35B-A3B-S/vllm/` |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` | ~0.75 GB | `~/.cache/huggingface/local/Qwen4-35B-A3B-Dflash2` |
| `hf` CLI | `huggingface_hub==2.6.0`, run through `uvx` | | uv's cache |

The model paths are fixed: the container mounts `~/.cache/huggingface` and the service refers to these exact
directories. Set `HF_TOKEN` if Hugging Face asks for one.

## 5. Network access during setup

| Host | For | Size |
| --- | --- | --- |
| Arch package mirrors | missing host packages only | small |
| `registry-1.docker.io` | the vLLM base image | ~28 GB |
| `huggingface.co` | model, drafter, and the `huggingface_hub` package via PyPI | ~25 GB |

After setup, the server runs without network access.

## Comparing your machine with the tested one

Run these and compare with the tables above. Include the output when you open an issue.

```bash
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
uname -mr
pacman -Q podman crun conmon passt netavark nvidia-container-toolkit libnvidia-container uv systemd
podman info --format '{{.Store.GraphDriverName}} cgroup={{.Host.CgroupsVersion}} {{.Host.OCIRuntime.Name}} {{.Host.NetworkBackend}} rootless={{.Host.Security.Rootless}}'
nvidia-ctk cdi list
findmnt -no FSTYPE,OPTIONS -T ~/.cache/huggingface
ulimit -Hl
```

The most likely differences, in order: an older NVIDIA driver (CUDA 13.5 needs a recent one), a missing or stale CDI
spec after a driver update, a different podman/quadlet version that generates the unit differently, and the base
image digest no longer being available on Docker Hub.
