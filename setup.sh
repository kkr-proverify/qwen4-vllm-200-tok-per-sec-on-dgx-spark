#!/usr/bin/env bash
# One-shot setup of a fast local Qwen4-35B-A3B-S server (vLLM + DFlash2 speculative decoding) on an NVIDIA DGX Spark
# (GB10) running Omarchy. Safe to re-run: finished steps are skipped.
#
#   ./setup.sh [--port N] [--bind ADDR] [--no-start] [--skip-download] [--rebuild] [--yes]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- pinned inputs ----------------------------------------------------------------------------------------------
BASE_IMAGE="docker.io/vllm/vllm-openai@sha256:20bfd4b1ecb07c671801cf648ab21bd54a169b478c53eaa43726db7d562cef7f"
MODEL_REPO="trymirai/Qwen4-35B-A3B-S"
MODEL_REV="02ae71c934cb3d0c5a8a946a8e73552c99681a18"        # the "vllm" branch
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
WHEEL_NAME="qwen4_s-0.1.0-py3-none-any.whl"                 # ships inside the model repo under vllm/
WHEEL_SHA256="f505c5635a8a97dc15fc1cf875b58e9d963ee4d9549f0d4026aae8d10d646560"
HF_HUB_VERSION="2.6.0"                                      # huggingface_hub, provides the `hf` download CLI

# Fixed: the container mounts ~/.cache/huggingface and the server command refers to these paths.
MODELS_DIR="$HOME/.cache/huggingface/local"
MODEL_DIR="$MODELS_DIR/Qwen4-35B-A3B-S"
DRAFT_DIR="$MODELS_DIR/Qwen4-35B-A3B-Dflash2"

IMAGE="localhost/qwen4s-spark:latest"
UNIT="qwen4s-spark"
QUADLET_DIR="$HOME/.config/containers/systemd"
LIBEXEC_DIR="$HOME/.local/libexec"
SERVED_NAME="qwen4-35b-a3b-s"
