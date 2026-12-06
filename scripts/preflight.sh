#!/usr/bin/env bash
# ExecStartPre for qwen4s-spark.service: refuse to start vLLM without enough free unified memory.
set -euo pipefail

MIN_KB=50331648  # 48 GiB
AVAIL_KB="$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)"
AVAIL_GIB="$(awk '/^MemAvailable:/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo)"

if [ "${AVAIL_KB:-0}" -lt "$MIN_KB" ]; then
  echo "ERROR: MemAvailable (${AVAIL_GIB} GiB) is below the 48 GiB safety threshold; refusing to start vLLM." >&2
  echo "Stop other GPU/LLM workloads (podman ps) and try again." >&2
  exit 1
fi

mkdir -p "$HOME/.cache/huggingface" "$HOME/.cache/vllm" "$HOME/.cache/triton" "$HOME/.cache/flashinfer"
echo "qwen4s-spark preflight OK: MemAvailable=${AVAIL_GIB} GiB"
