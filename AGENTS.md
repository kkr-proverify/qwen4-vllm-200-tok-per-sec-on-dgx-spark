# Instructions for a coding agent

You are setting up this repository on a person's NVIDIA DGX Spark. The goal is a local, OpenAI-compatible server for
Qwen4-35B-A3B-S on `http://127.0.0.1:8000/v1`, running as the systemd user service `qwen4s-spark`, that decodes at
roughly the speeds in the README.

`setup.sh` does all of the work. Your job is to check the machine first, get the few steps that need a password done
by the person, run the script, watch it, and report clearly. Read `README.md` and `DEPENDENCIES.md` before you start.

| Step | What you do |
| --- | --- |
| 1 | Check the machine against `DEPENDENCIES.md` |
| 2 | Hand the person any missing `sudo` commands; wait |
| 3 | Run `./setup.sh` in the background with a log |
| 4 | Verify the service, `/v1/models`, and `scripts/bench.py` |
| 5 | Report results (or a failure package for an issue) |

## Rules

1. **Ask before anything that affects the rest of the machine.** That means stopping or disabling another service or
   container, freeing memory, installing packages, editing files outside this repository, or using `--bind 0.0.0.0`
   (which exposes the API, with no authentication, to the whole network).
2. **You can't type a password.** When a step needs `sudo`, give the person the exact command and wait until they
   say it's done. In Claude Code they can type `! <command>` to run it in the session.
3. **Don't change the pinned inputs or the image.** Leave the pins at the top of `setup.sh`, `image/` and `patches/`
   alone. The overlay files replace whole files of one exact vLLM build, so "updating" anything breaks it. If a pinned
   download is gone, stop and report it (see Troubleshooting).
4. **Don't run as root, and don't pass `--yes`** unless the person asks you to. Its only confirmation is the warning
   that the GPU isn't a GB10, and on a different GPU you should stop anyway.
5. **Re-running `setup.sh` is safe.** Finished steps are skipped, so after fixing a problem, just run it again.
6. **Mind the heat.** GB10 boxes can power off hard under sustained load. Don't run load tests beyond
   `scripts/bench.py` unless asked.

## Step 1: check the machine

Run these and compare the output with the tested versions in `DEPENDENCIES.md`:

```bash
uname -m                                                                # must be aarch64
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader   # expect: NVIDIA GB10, <driver>, 12.1
id -u                                                                   # must not be 0
command -v pacman podman nvidia-ctk uv curl python3
nvidia-ctk cdi list 2>/dev/null | grep -x 'nvidia.com/gpu=all'
df -h ~ ; free -g
ss -ltn 'sport = :8000'
podman ps 2>/dev/null
pacman -Q podman nvidia-container-toolkit uv 2>/dev/null
```

Decide:

- **Not aarch64, or the GPU isn't `NVIDIA GB10`:** stop and tell the person this setup only targets the DGX Spark.
- **`nvidia-smi` missing or failing:** stop. The NVIDIA driver must be installed first; `setup.sh` never installs
  it. Tested driver: 620.73.04.
- **Driver older than 620.73.04:** warn the person that the image uses CUDA 13.5, which needs a recent driver, and
  that the minimum working version is unknown. Continue only if they agree; step 6 of `setup.sh` will show whether it works.
- **No `pacman`:** this isn't an Arch-based system. Ask the person to install podman, nvidia-container-toolkit,
  uv, curl and python 3 with their package manager, and to set up CDI (step 2 below).
- **Less than ~60 GB free:** ask the person what to free; don't delete anything yourself.
- **Port 8000 in use, or another LLM server running** (`podman ps`, `ollama`, other vLLM containers): the server needs
  at least 48 GiB of free memory and the port. Ask whether to stop it, or plan to use `--port 8001`.

## Step 2: the steps that need sudo

Only if something is missing, give the person these commands to run themselves:

```bash
# missing packages (only the ones step 1 showed are missing)
sudo pacman -S --needed podman nvidia-container-toolkit uv curl python

# no nvidia.com/gpu=all CDI device
sudo mkdir -p /etc/cdi && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
sudo systemctl enable --now nvidia-cdi-refresh.path    # optional; keeps the spec current after driver updates
```

Then confirm with `nvidia-ctk cdi list`, which should print `nvidia.com/gpu=all`. With these done, `setup.sh` won't
need `sudo` at all.

## Step 3: run the setup

The first run downloads ~55 GB (a ~28 GB container image and ~25 GB of models), builds the image, and then spends a
few minutes compiling kernels on the first start. On a slow connection this takes well over an hour. Run it in
the background with a log, so your command timeout doesn't kill it:

```bash
./setup.sh 2>&1 | tee setup.log          # add --port 8001 if 8000 is taken
```

If your tool can't run things in the background, use `nohup ./setup.sh > setup.log 2>&1 &` and check
`tail -n 30 setup.log` every few minutes. The script prints numbered steps (`==> [N] ...`) and either ends with
`Done.` and exits 0, or prints `ERROR:` with the reason and exits non-zero.

If Hugging Face refuses the download (401/403), ask the person for a token and run again with `HF_TOKEN` set in the
environment. Don't write the token to any file.

## Step 4: check that it works

```bash
systemctl --user is-active qwen4s-spark                  # active
curl -s http://127.0.0.1:8000/v1/models                  # lists qwen4-35b-a3b-s
python3 scripts/bench.py                                  # add --base-url http://127.0.0.1:PORT/v1 for another port
```

`bench.py` prints decode speed for a prose and a code prompt. On the author's machine prose gave ~100–115 tok/s and
code ~140–185 tok/s. Results within roughly 15% of that mean it works as intended. Much lower numbers usually mean
another process is using the GPU (check `nvidia-smi`) or the GPU is hot and throttling.

## Troubleshooting

First collect `tail -n 60 setup.log` and `journalctl --user -u qwen4s-spark -n 200 --no-pager`.

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `sudo: a password is required` / `a terminal is required` | the script reached a sudo step | do Step 2 with the person, then re-run |
| `This will probably not work. (re-run with --yes ...)` | the GPU isn't a GB10 | stop; unsupported hardware |
| `could not pull docker.io/vllm/vllm-openai@sha256:20bfd4…` | network, or Docker Hub deleted the pinned nightly | retry once; if it says "manifest unknown", stop and report it to the repository owner. Don't substitute another image |
| `does not match the pinned sha256` | the model download isn't the pinned revision or is incomplete | delete `~/.cache/huggingface/local/Qwen4-35B-A3B-S` **after asking**, and re-run |
| `the container can't access the GPU` | no or stale CDI spec, or a driver too old for CUDA 13.5 | redo the CDI commands in Step 2; if it still fails, report the driver version |
| `systemd did not generate qwen4s-spark.service` | the podman/quadlet version differs | report the generator output printed above the error and `pacman -Q podman` |
| `MemAvailable ... below the 48 GiB` or `only N GiB of memory is available` | another model server or a big job | ask the person what to stop |
| `port 8000 is already in use` | another server | ask, or re-run with `--port 8001` |
| `setrlimit` / memlock error when the container starts | the system refuses `--ulimit memlock=-1` | see README, Troubleshooting; unlimited memlock isn't actually needed |
| `crashed while starting` / restart loop | read the journal | report the last 200 journal lines; look for `CUDA error`, `out of memory`, `Xid` |
| the machine powers off | thermal shutdown | after reboot, run `./setup.sh --no-start` and then start it once more while watching `nvidia-smi --query-gpu=temperature.gpu.tlimit --format=csv -l 5` |

Don't fix failures by editing `setup.sh`, the quadlet or the image. If none of the above applies, stop and report.

## Step 5: report to the person

End with a short report:

- whether it works, and the API URL and model name (`qwen4-35b-a3b-s`)
- the `bench.py` numbers next to the README's
- anything that differs from `DEPENDENCIES.md` (driver, podman, nvidia-container-toolkit versions)
- what changed on their system: packages installed, `/etc/cdi/nvidia.yaml`, the `qwen4s-spark` user service (starts
  at every login and holds ~55 GB of memory while running), and the ~55 GB of downloads
- how to stop it (`systemctl --user stop qwen4s-spark`) and uninstall it (`./uninstall.sh`, add `--purge` to delete
  the image and models)

If it failed, include the step number, the error lines, the journal excerpt and the version differences, so the
person can open an issue on the repository with the bug report template.
