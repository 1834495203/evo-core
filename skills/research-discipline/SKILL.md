---
name: research-discipline
description: Mandatory workspace confinement (all downloads/caches in workspace, external paths read-only), asynchronous execution with live log monitoring, and preferring git-cloned reference source code over re-implementing papers from scratch.
---

# Research Execution Discipline

Follow these three rules throughout every research run.

## 1. Strict Workspace Confinement (Read-Only Outside Workspace)

- **All writes stay inside the current workspace**: Datasets, pretrained weights, downloaded papers, caches, and temporary files must be saved inside the workspace (e.g., `./data/`, `./assets/`, `./papers/`, `./.cache/`, `./.tmp/`).
- **Redirect implicit caches**: Before running Python, pip, or training/eval commands on local or remote targets, explicitly bind cache/temp environment variables into the workspace:
  ```bash
  mkdir -p .cache/torch .cache/hf .cache/pip .tmp
  export TORCH_HOME="$PWD/.cache/torch"
  export HF_HOME="$PWD/.cache/hf"
  export XDG_CACHE_HOME="$PWD/.cache"
  export PIP_CACHE_DIR="$PWD/.cache/pip"
  export TMPDIR="$PWD/.tmp"
  ```
- **Never write outside the workspace**: Do NOT write to `../scratch/`, `/tmp/`, `~/.cache/`, or parent directories.
- **External directories are strictly read-only**: Pre-mounted datasets (e.g. `/root/autodl-pub/...`) and system directories must only be read, never modified. If you need to preprocess, filter, or convert external data, copy or write the derived output into `./data/` inside the workspace.
- **Use structured file tools**: Modify project code with `edit_file` / `write_file` instead of `sed -i` or inline `python -c` string replacement via `execute`.

## 2. Asynchronous Execution & Live Log Monitoring

- **Do not block blindly on long tasks**:
  - For experiments and diagnostics, launch asynchronously (`run_experiment` or `run_diagnostic` with `wait=False`).
  - Monitor live progress (`stdout_tail` / `stderr_tail`) with `read_evidence(reference=...)` or bounded `wait_for_evidence(..., wait_seconds=60..120)` so you can catch NaNs, loss explosions, or OOMs early.
- **Background shell commands**:
  - On local targets, use `run_in_background` and poll live output with `check_process` (and `stop_process` if needed).
  - On remote SSH targets where `execute` is synchronous, prefer `run_diagnostic(..., wait=False)` + `read_evidence` for long preprocessing/download scripts; if using shell backgrounding, redirect logs inside `./.tmp/<task>.log` and inspect with `tail -n 40 ./.tmp/<task>.log` rather than long `sleep` loops.

## 3. Clone Reference Source Code with `git` Before Coding From Scratch

- **Search & clone official code first**: Before re-implementing a baseline or reference paper solely from equations in a PDF/HTML, use `search_github` (and check URLs in the paper) to locate the official or well-cited implementation.
- **Clone into the workspace**: Pull the repository into `./third_party/<repo_name>` using shallow clone:
  ```bash
  mkdir -p third_party
  git clone --depth 1 <repo_url> third_party/<repo_name>
  ```
- **Verify key details from code**: Inspect the cloned repo for exact architectural details, time-embedding scales, loss weighting, EMA decay, and optimizer settings before adapting or writing your lightweight benchmark.
- **Fallback**: If the repository is unreachable or mismatched (e.g., ImageNet-256 only when you need CIFAR-10), document why and keep your adapted code inside the workspace, referencing the exact design choices from the paper/repo.
