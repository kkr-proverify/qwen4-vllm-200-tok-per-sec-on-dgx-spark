#!/usr/bin/env bash
# One-shot setup of a fast local Qwen4-35B-A3B-S server (vLLM + DFlash2 speculative decoding) on an NVIDIA DGX Spark
# (GB10) running Omarchy. Safe to re-run: finished steps are skipped.
#
#   ./setup.sh [--port N] [--bind ADDR] [--no-start] [--skip-download] [--rebuild] [--yes]
#
# Steps (search for "---- N."):
#   1. sanity        2. packages     3. CDI / GPU access   4. disk space
#   5. models        6. image + GPU  7. systemd service    8. start + bench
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

# ---- options ----------------------------------------------------------------------------------------------------
PORT=8000 BIND=127.0.0.1 START=1 DOWNLOAD=1 REBUILD=0 YES=0
usage() { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; cat <<EOF

Options:
  --port N          host port for the OpenAI-compatible API (default 8000)
  --bind ADDR       host address to bind (default 127.0.0.1; use 0.0.0.0 to expose on your LAN)
  --no-start        install everything but don't start the service
  --skip-download   don't contact Hugging Face (models must already be present)
  --rebuild         rebuild the container image even if it is up to date
  --yes, -y         don't ask for confirmation
  --help, -h        show this help

Set HF_TOKEN if your Hugging Face account needs a token for downloads.
EOF
}
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="${2:?--port needs a value}"; shift ;;
    --bind) BIND="${2:?--bind needs a value}"; shift ;;
    --no-start) START=0 ;;
    --skip-download) DOWNLOAD=0 ;;
    --rebuild) REBUILD=1 ;;
    -y|--yes) YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
[[ "$PORT" =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || { echo "invalid --port: $PORT" >&2; exit 2; }

# ---- helpers ----------------------------------------------------------------------------------------------------
if [ -t 1 ]; then B=$'\e[1m' G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' N=$'\e[0m'; else B='' G='' Y='' R='' N=''; fi
STEP=0
step() { STEP=$((STEP + 1)); printf '\n%s==> [%d] %s%s\n' "$B" "$STEP" "$*" "$N"; }
ok()   { printf '    %s✓%s %s\n' "$G" "$N" "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '    %s!%s %s\n' "$Y" "$N" "$*"; }
die()  { printf '\n%sERROR:%s %s\n' "$R" "$N" "$*" >&2; exit 1; }
confirm() {
  [ "$YES" = 1 ] && return 0
  [ -t 0 ] || die "$1 (re-run with --yes to continue anyway)"
  read -r -p "    $1 Continue? [y/N] " a; [[ "$a" =~ ^[Yy] ]] || die "aborted"
}
have() { command -v "$1" >/dev/null 2>&1; }
existing() { local d="$1"; while [ ! -e "$d" ]; do d="$(dirname "$d")"; done; echo "$d"; }
free_gb() { df -Pk "$(existing "$1")" | awk 'NR==2 { print int($4 / 1048576) }'; }
fs_of() { df -P "$(existing "$1")" | awk 'NR==2 { print $1 }'; }
health_host() { if [ "$BIND" = 0.0.0.0 ] || [ "$BIND" = "::" ]; then echo 127.0.0.1; else echo "$BIND"; fi; }

# ---- 1. sanity --------------------------------------------------------------------------------------------------
step "Checking the machine"
[ "$(id -u)" != 0 ] || die "run as your normal user, not root (sudo is used only where needed)"
[ "$(uname -m)" = aarch64 ] || die "this setup is for the DGX Spark (aarch64); this machine is $(uname -m)"
have nvidia-smi || die "nvidia-smi not found: install and load the NVIDIA driver first"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" || true
[ -n "$GPU" ] || die "nvidia-smi can't see a GPU: check the NVIDIA driver (nvidia-smi)"
if [ "$GPU" = "NVIDIA GB10" ]; then ok "GPU: $GPU"; else
  warn "GPU is '$GPU', not 'NVIDIA GB10': the kernels and settings here are tuned for the DGX Spark (SM121)."
  confirm "This will probably not work."
fi
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  . /etc/os-release; ok "OS: ${PRETTY_NAME:-unknown}"
fi
MEM_GB="$(awk '/^MemTotal:/ { print int($2 / 1048576) }' /proc/meminfo)"
[ "$MEM_GB" -ge 100 ] || warn "only ${MEM_GB} GiB of memory; the server needs ~48 GiB free"

# ---- 2. packages ------------------------------------------------------------------------------------------------
step "Installing missing packages"
declare -A PKG_FOR=([podman]=podman [nvidia-ctk]=nvidia-container-toolkit [uv]=uv [curl]=curl [python3]=python)
missing=()
for cmd in podman nvidia-ctk uv curl python3; do have "$cmd" || missing+=("${PKG_FOR[$cmd]}"); done
if [ ${#missing[@]} -eq 0 ]; then ok "podman, nvidia-container-toolkit, uv, curl and python are installed"
elif have pacman; then
  info "sudo is needed to install: ${missing[*]}"
  sudo pacman -S --needed --noconfirm "${missing[@]}"
  ok "installed ${missing[*]}"
else
  die "missing packages (${missing[*]}) and no pacman: install them with your package manager and re-run"
fi

# ---- 3. GPU access for containers (CDI) -------------------------------------------------------------------------
step "Making the GPU available to podman (CDI)"
if nvidia-ctk cdi list 2>/dev/null | grep -qx 'nvidia.com/gpu=all'; then
  ok "CDI device nvidia.com/gpu=all exists"
else
  info "sudo is needed to write the CDI spec to /etc/cdi/nvidia.yaml"
  sudo mkdir -p /etc/cdi
  sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml >/dev/null
  nvidia-ctk cdi list 2>/dev/null | grep -qx 'nvidia.com/gpu=all' || die "CDI spec generation failed (see: sudo nvidia-ctk cdi generate)"
  ok "generated /etc/cdi/nvidia.yaml"
  if systemctl list-unit-files nvidia-cdi-refresh.path >/dev/null 2>&1; then
    # Keeps the CDI spec current after driver updates.
    if sudo systemctl enable --now nvidia-cdi-refresh.path >/dev/null 2>&1; then ok "enabled nvidia-cdi-refresh.path"
    else warn "could not enable nvidia-cdi-refresh.path; after driver updates re-run this script"; fi
  fi
fi

# ---- 4. disk space ----------------------------------------------------------------------------------------------
step "Checking disk space"
need_models=0 need_image=0
[ -f "$MODEL_DIR/trellis-head.safetensors" ] || need_models=$((need_models + 26))
[ -f "$DRAFT_DIR/model.safetensors" ] || need_models=$((need_models + 1))
if ! podman image exists "$IMAGE"; then
  if podman image exists "$BASE_IMAGE"; then need_image=2; else need_image=35; fi
fi
GRAPHROOT="$(podman info --format '{{.Store.GraphRoot}}' 2>/dev/null || echo "$HOME/.local/share/containers/storage")"
models_free="$(free_gb "$MODELS_DIR")" image_free="$(free_gb "$GRAPHROOT")"
if [ "$(fs_of "$GRAPHROOT")" = "$(fs_of "$MODELS_DIR")" ]; then
  # Same filesystem: both needs come out of the same free space.
  [ "$models_free" -ge $((need_models + need_image)) ] || die "need ~$((need_models + need_image)) GB free in $HOME, have ${models_free} GB"
else
  [ "$models_free" -ge "$need_models" ] || die "need ~${need_models} GB free for models in $MODELS_DIR, have ${models_free} GB"
  [ "$image_free" -ge "$need_image" ] || die "need ~${need_image} GB free for the image in $GRAPHROOT, have ${image_free} GB"
fi
ok "enough space (models need ~${need_models} GB more, image ~${need_image} GB more)"

# ---- 5. models --------------------------------------------------------------------------------------------------
step "Downloading the models (~25 GB the first time)"
if [ "$DOWNLOAD" = 1 ]; then
  mkdir -p "$MODELS_DIR"
  # Progress bars go to stderr; stdout only repeats the target path.
  hf_dl() { uvx --quiet --from "huggingface_hub==$HF_HUB_VERSION" hf download "$1" --revision "$2" --local-dir "$3" >/dev/null; }
  info "$MODEL_REPO @ ${MODEL_REV:0:12} -> $MODEL_DIR"
  hf_dl "$MODEL_REPO" "$MODEL_REV" "$MODEL_DIR"
  info "$DRAFT_REPO @ ${DRAFT_REV:0:12} -> $DRAFT_DIR"
  hf_dl "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR"
else
  info "skipped (--skip-download)"
fi
for f in "$MODEL_DIR/config.json" "$MODEL_DIR/trellis.safetensors.index.json" "$MODEL_DIR/trellis-head.safetensors" \
         "$MODEL_DIR/vllm/$WHEEL_NAME" "$DRAFT_DIR/config.json" "$DRAFT_DIR/model.safetensors"; do
  [ -f "$f" ] || die "missing $f (re-run without --skip-download)"
done
echo "$WHEEL_SHA256  $MODEL_DIR/vllm/$WHEEL_NAME" | sha256sum --check --quiet - \
  || die "$WHEEL_NAME does not match the pinned sha256: the model download is not the expected revision"
ok "models present and verified"

# ---- 6. container image -----------------------------------------------------------------------------------------
step "Building the container image $IMAGE"
HASH="$( { (cd "$REPO_DIR/image" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); echo "$WHEEL_SHA256"; } \
  | sha256sum | cut -c1-16)"
CURRENT="$(podman image inspect "$IMAGE" --format '{{index .Labels "qwen4s-spark.hash"}}' 2>/dev/null || true)"
if [ "$REBUILD" = 0 ] && [ "$CURRENT" = "$HASH" ]; then
  ok "image is up to date ($HASH)"
else
  if ! podman image exists "$BASE_IMAGE"; then
    info "pulling the vLLM base image (~28 GB, pinned by digest)..."
    podman pull "$BASE_IMAGE" \
      || die "could not pull $BASE_IMAGE (nightly digests can disappear from Docker Hub; see README, Troubleshooting)"
  fi
  CTX="$(mktemp -d)"; trap 'rm -rf "$CTX"' EXIT
  cp -r "$REPO_DIR/image/." "$CTX/"
  cp "$MODEL_DIR/vllm/$WHEEL_NAME" "$CTX/"
  podman build --label "qwen4s-spark.hash=$HASH" -t "$IMAGE" "$CTX"
  rm -rf "$CTX"; trap - EXIT
  ok "built $IMAGE ($HASH)"
fi

step "Checking that containers can see the GPU"
podman run --rm --device nvidia.com/gpu=all --entrypoint nvidia-smi "$IMAGE" -L | sed 's/^/    /' \
  || die "the container can't access the GPU: check 'nvidia-ctk cdi list' and the NVIDIA driver"
ok "GPU visible inside the container"

# ---- 7. systemd service -----------------------------------------------------------------------------------------
step "Installing the $UNIT user service"
mkdir -p "$QUADLET_DIR" "$LIBEXEC_DIR"
install -m 755 "$REPO_DIR/scripts/preflight.sh" "$LIBEXEC_DIR/qwen4s-spark-preflight.sh"
sed -e "s|@BIND@|$BIND|g" -e "s|@PORT@|$PORT|g" "$REPO_DIR/quadlet/qwen4s-spark.container.in" > "$QUADLET_DIR/$UNIT.container"
systemctl --user daemon-reload
if ! systemctl --user cat "$UNIT.service" >/dev/null 2>&1; then
  /usr/lib/systemd/system-generators/podman-system-generator --user --dryrun 2>&1 | tail -20 >&2 || true
  die "systemd did not generate $UNIT.service from $QUADLET_DIR/$UNIT.container (generator output above)"
fi
ok "installed $QUADLET_DIR/$UNIT.container (starts automatically at login)"

# ---- 8. start ---------------------------------------------------------------------------------------------------
URL="http://$(health_host):$PORT/v1"
if [ "$START" = 1 ]; then
  step "Starting the server (first start compiles kernels and CUDA graphs: a few minutes)"
  if ! systemctl --user is-active --quiet "$UNIT.service"; then
    if ss -ltnH "sport = :$PORT" | grep -q .; then
      die "port $PORT is already in use (ss -ltnp 'sport = :$PORT'); stop that server or use --port"
    fi
    avail="$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)"
    if [ "$avail" -lt 48 ]; then
      warn "only ${avail} GiB of memory is available; the server needs 48 GiB. Running containers:"
      podman ps --format '      {{.Names}}  ({{.Image}})'
      die "free some memory (stop other LLM servers) and re-run"
    fi
  fi
  show_log() { journalctl --user -u "$UNIT" -n 80 --no-pager >&2; }
  start=$SECONDS
  systemctl --user restart "$UNIT.service" || { show_log; die "$UNIT.service failed to start (log above)"; }
  restarts0="$(systemctl --user show -p NRestarts --value "$UNIT.service")"
  until curl -sf --max-time 2 "$URL/models" >/dev/null 2>&1; do
    # Restart=on-failure turns a crash into an auto-restart loop rather than a "failed" state, so watch both.
    if [ "$(systemctl --user show -p ActiveState --value "$UNIT.service")" = failed ] ||
       [ "$(systemctl --user show -p NRestarts --value "$UNIT.service")" != "$restarts0" ]; then
      show_log; die "$UNIT.service crashed while starting (log above)"
    fi
    [ $((SECONDS - start)) -lt 1200 ] || die "server not ready after 20 minutes: journalctl --user -u $UNIT -f"
    printf '\r    waiting for %s ... %ds ' "$URL" $((SECONDS - start))
    sleep 3
  done
  printf '\r'; ok "server ready after $((SECONDS - start)) s"

  step "Measuring single-stream decode speed"
  python3 "$REPO_DIR/scripts/bench.py" --base-url "$URL" --model "$SERVED_NAME" | sed 's/^/    /' \
    || warn "benchmark failed (the server is up, though)"
fi

# ---- done -------------------------------------------------------------------------------------------------------
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != yes ]; then
  printf '\n    Note: the service starts when you log in. To start it at boot without logging in: loginctl enable-linger\n'
fi
cat <<EOF

${B}Done.${N} OpenAI-compatible API: ${B}$URL${N}  (model: $SERVED_NAME)

  curl $URL/chat/completions -H 'Content-Type: application/json' \\
    -d '{"model": "$SERVED_NAME", "messages": [{"role": "user", "content": "Hello!"}]}'

  status/logs:  systemctl --user status $UNIT    journalctl --user -u $UNIT -f
  stop/start:   systemctl --user stop $UNIT      systemctl --user start $UNIT
  speed test:   $REPO_DIR/scripts/bench.py --base-url $URL
  uninstall:    $REPO_DIR/uninstall.sh [--purge]
EOF
