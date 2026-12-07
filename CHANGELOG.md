# Changelog

## Unreleased

- Docs: clearer README (table of contents, quick facts, setup earlier), agent step overview in `AGENTS.md`, layer
  index in `DEPENDENCIES.md`, and technical vLLM/plugin notes moved to `docs/CHANGES.md`. No functional changes.

## 0.1.0

First release.

- `setup.sh`: one-shot installer for Qwen4-35B-A3B-S with DFlash2 speculative decoding on a DGX Spark (GB10)
  running Omarchy, served as a rootless podman quadlet.
- Pinned inputs: vLLM nightly `cu135-nightly-3d7020db2ea8e435eee38150c48bb758d9e34749`
  (`sha256:20bfd4b1ecb0…`), model revision `02ae71c934cb`, drafter revision `cb9d9b218715`, and the `qwen4_s` 0.1.0
  wheel checked by sha256.
- The `hf` download CLI is pinned too (`huggingface_hub==2.6.0`, run with `uvx`).
- `DEPENDENCIES.md`: every dependency with the exact version it was tested on, including the host packages and the
  NVIDIA driver, which are not pinned.
- GB10 (SM121) kernel and plugin changes in `image/overlay/`, recorded as diffs in `patches/`.
