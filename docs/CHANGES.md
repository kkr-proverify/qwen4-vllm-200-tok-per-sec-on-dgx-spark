# Changes relative to stock vLLM and the plugin

This repository does not redistribute the `qwen4_s` plugin wheel. The wheel ships with the model download
(`vllm/` folder of the model repo), and `setup.sh` checks its sha256 before building.

`image/overlay/` replaces whole files of one pinned vLLM nightly, so [`patches/`](../patches/) is where to read what
actually changed. After editing the overlay, run `scripts/make-diffs.sh` to refresh the diffs. To port to a newer
vLLM nightly, apply the vLLM diffs to that nightly's files and resolve any conflicts.

## Serving setup

- DFlash2 drafter (5 layers, weights quantized to NVFP4 at load) proposing 7 tokens per step, with block
  verification.
- CUDA graphs captured for up to 16 requests (16 × 8 verify tokens = 128, the MoE kernel's pair-token tile), so both
  target and drafter run fully graph-captured.
- fp8 KV cache, fixed at 8 GiB (~330k tokens).

## GB10 (SM121) kernel work

All lossless. Lives in `image/overlay/`.

- Trellis-dense layers and `lm_head` decoded on the fly into INT8 Tensor Core MMA, bit-exact (~228 GB/s on `lm_head`,
  close to the GB10's ~236 GB/s measured memory bandwidth).
- MoE expert GEMV kernels retuned for 48 SMs with zero register spills.
- The n-gram embedding lookup made CUDA-graph capturable, which removes graph breaks.
- Reduced 64k-token draft vocabulary head (FR-Spec style) for the drafter.
- SM121 CuTeDSL plans for the skinny GEMMs and hyper-connection mixes.
- Auxiliary hidden-state taps that feed DFlash2 without recomputation.

## Plugin fixes

- Compatibility with vLLM 0.35. The plugin was built for 0.34 (`image/overlay/qwen4_s/model.py`).
- **Startup went from 37 minutes to under 1 minute.** Copying tensors to the GPU straight from a safetensors mmap of
  an uncached file ran at a few MB/s on the GB10. Tensors are now copied into ordinary memory first
  (`image/patch_qwen4_s.py`).
- Correct drafter embedding for the model's built-in MTP head, not used by default
  (`image/overlay/qwen4_s/model.py`).
