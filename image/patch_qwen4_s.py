"""Build-time fix to the qwen4_s 0.1.0 plugin for files that image/overlay/ does not replace.

The plugin's model.py fixes (vLLM 0.35 compatibility and the MTP drafter embedding) live in image/overlay/qwen4_s/model.py,
which is copied over the installed plugin after this script runs; see patches/qwen4_s_model.py.diff.
"""
import pathlib

import qwen4_s

# Startup fix: Package.tensor() returned safetensors' mmap-backed CPU tensor, and the callers move it to the GPU with
# .to(device). On GB10 a host-to-device copy straight from a file-backed mmap of a not-yet-cached, btrfs-zstd file runs
# at a few MB/s (measured: 93 MB in 58 s, vs 0.09 s to read the same tensor into ordinary memory first), which made
# loading the ~10 GB of trellis tapes take ~37 minutes. Materialize the tensor in anonymous CPU memory first.
pkg = pathlib.Path(qwen4_s.__file__).with_name("package.py")
s = pkg.read_text()
old_get = "            return handle.get_tensor(name)\n"
new_get = "            return handle.get_tensor(name).clone()  # copy out of the mmap before any .to(cuda)\n"
assert s.count(old_get) == 1, "qwen4_s package.py changed; load-speed patch no longer applies"
pkg.write_text(s.replace(old_get, new_get))
print("patched", pkg)
