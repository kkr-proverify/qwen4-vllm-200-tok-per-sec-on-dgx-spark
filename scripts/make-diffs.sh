#!/usr/bin/env bash
# Regenerate patches/*.diff: what image/overlay/ changes relative to the pinned vLLM base image and the qwen4_s wheel.
# The overlay replaces whole files, so these diffs are the reviewable record of the changes, and the starting point for
# porting them to a newer vLLM nightly.
#
#   scripts/make-diffs.sh [path/to/qwen4_s-0.1.0-py3-none-any.whl]
#
# Needs podman, python3 and the base image (setup.sh pulls it). The wheel defaults to the copy in the model download.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="$(sed -n 's/^BASE_IMAGE="\(.*\)"$/\1/p' "$REPO_DIR/setup.sh")"
WHEEL="${1:-$HOME/.cache/huggingface/local/Qwen4-35B-A3B-S/vllm/qwen4_s-0.1.0-py3-none-any.whl}"
SITE=/usr/local/lib/python3.14/dist-packages
OVERLAY="$REPO_DIR/image/overlay"
OUT="$REPO_DIR/patches"

[ -n "$BASE_IMAGE" ] || { echo "could not read BASE_IMAGE from setup.sh" >&2; exit 1; }
[ -f "$WHEEL" ] || { echo "wheel not found: $WHEEL (pass its path)" >&2; exit 1; }
podman image exists "$BASE_IMAGE" || { echo "base image not present; pull it first: podman pull $BASE_IMAGE" >&2; exit 1; }

ORIG="$(mktemp -d)"
cid=""
trap 'rm -rf "$ORIG"; [ -z "$cid" ] || podman rm -f "$cid" >/dev/null 2>&1 || true' EXIT
cid="$(podman create --entrypoint true "$BASE_IMAGE")"

mkdir -p "$OUT"
rm -f "$OUT"/*.diff
cd "$OVERLAY"
find . -type f | LC_ALL=C sort | while read -r f; do
  f="${f#./}"
  mkdir -p "$ORIG/$(dirname "$f")"
  case "$f" in
    qwen4_s/*) python3 -I -c 'import sys, zipfile; sys.stdout.buffer.write(zipfile.ZipFile(sys.argv[1]).read(sys.argv[2]))' \
                 "$WHEEL" "$f" > "$ORIG/$f" ;;
    *) podman cp "$cid:$SITE/$f" "$ORIG/$f" ;;
  esac
  name="$(echo "$f" | tr / _).diff"
  # diff exits 1 when the files differ, which is the expected case.
  (cd "$ORIG" && diff -u --label "a/$f" --label "b/$f" "$f" "$OVERLAY/$f") > "$OUT/$name" || [ $? -eq 1 ]
  echo "$(grep -c '^[+-][^+-]' "$OUT/$name" || true) changed lines  patches/$name"
done
