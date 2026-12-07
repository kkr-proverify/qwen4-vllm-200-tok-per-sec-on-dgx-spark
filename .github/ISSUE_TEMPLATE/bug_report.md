---
name: Bug report
about: setup.sh or the server doesn't work as described
---

**What happened**



**What you expected**



**Which step failed** (from `setup.sh` output `==> [N] ...`, or "after setup")



**Machine** (paste command output)

```bash
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
uname -mr
podman --version
pacman -Q nvidia-container-toolkit 2>/dev/null || true
```

- Omarchy version, or other distribution:

**Logs**

`./setup.sh` from the failing step, and `journalctl --user -u qwen4s-spark -n 200 --no-pager`:

```
```

**Speed** (if the server starts), `scripts/bench.py`:

```
```
