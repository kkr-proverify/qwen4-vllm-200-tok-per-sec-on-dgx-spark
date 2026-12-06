#!/usr/bin/env bash
# Remove the qwen4s-spark service.
#   ./uninstall.sh            stop the service, remove the unit and preflight script (keeps image and models)
#   ./uninstall.sh --purge    also delete the container image (~29 GB) and the downloaded models (~25 GB)
set -euo pipefail
PURGE=0 YES=0
for a in "$@"; do
  case "$a" in
    --purge) PURGE=1 ;;
    -y|--yes) YES=1 ;;
    -h|--help) sed -n '2,4p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

UNIT=qwen4s-spark
systemctl --user stop "$UNIT.service" 2>/dev/null || true
rm -f "$HOME/.config/containers/systemd/$UNIT.container" "$HOME/.local/libexec/qwen4s-spark-preflight.sh"
systemctl --user daemon-reload
echo "Removed the $UNIT service."

if [ "$PURGE" = 1 ]; then
  MODELS=("$HOME/.cache/huggingface/local/Qwen4-35B-A3B-S" "$HOME/.cache/huggingface/local/Qwen4-35B-A3B-Dflash2")
  if [ "$YES" != 1 ]; then
    printf 'Delete localhost/qwen4s-spark:latest and:\n'; printf '  %s\n' "${MODELS[@]}"
    read -r -p "Continue? [y/N] " a; [[ "$a" =~ ^[Yy] ]] || { echo "kept image and models"; exit 0; }
  fi
  podman rmi localhost/qwen4s-spark:latest 2>/dev/null || true
  rm -rf "${MODELS[@]}"
  echo "Deleted the image and models. The vLLM base image is still cached; remove it with:"
  echo "  podman rmi docker.io/vllm/vllm-openai@sha256:20bfd4b1ecb07c671801cf648ab21bd54a169b478c53eaa43726db7d562cef7f"
fi
