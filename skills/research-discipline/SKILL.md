---
name: research-discipline
description: Mandatory workspace confinement (all downloads/caches in workspace, external paths read-only), asynchronous execution with live log monitoring, and preferring git-cloned reference source code over re-implementing papers from scratch.
---

# Research Execution Discipline

Follow these three rules throughout every research run.

## 1. Strict Workspace Confinement (Read-Only Outside Workspace)

- **All writes stay inside the current workspace**: Datasets, pretrained weights, downloaded papers, caches, and temporary files must be saved inside the workspace (e.g., `./data/`, `./assets/`, `./papers/`, `./.cache/`, `./.tmp/`).
- **Isolate Python packages inside a workspace `.venv`**: Never `pip install` into the global/system Python (e.g. `/root/miniconda3`). Create a workspace virtual environment inheriting system PyTorch/CUDA:
  ```bash
  /root/miniconda3/bin/python -m venv --system-site-packages .venv
  ```
  Install new dependencies into `./.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ...` (with `PIP_CACHE_DIR="$PWD/.cache/pip"`).
- **Register created environments in the harness**: Immediately after setting up a workspace `.venv`, conda/mamba env, or non-Python toolchain (C++/Rust/Julia/CUDA/etc.), register it with `register_environment(name=..., python=".venv/bin/python", env={...}, path_prepend=[...], activate_script=..., target=..., is_default=True)`. Once registered as default for a target, `execute`, `run_diagnostic`, and `run_experiment` automatically use it (along with workspace cache env vars if included in `env`); pass `env_name=...` to select another registered environment or `env_name="none"` to use the bare system environment.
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

- **Never block blindly on large sweeps**:
  - For experiments and diagnostics, always launch asynchronously (`run_experiment(..., wait=false)` or `run_diagnostic(..., wait=false)`) unless it is a < 1 minute smoke check.
  - Split large experiment matrices into smaller independent jobs (so a single failure or early insight does not waste an entire 30–60 minute batch), and use the waiting time to read papers, analyze completed results, or prepare the next script.
  - Monitor live progress (`stdout_tail` / `stderr_tail`) with `read_evidence(reference=...)` or bounded `wait_for_evidence(..., wait_seconds=60..120)` so you can catch NaNs, loss explosions, or OOMs early.
- **Keep smoke tests and math checks out of `run_experiment`**:
  - Use `run_diagnostic(kind="test"|"debug", ...)` for unit tests, shape checks, and synthetic toy diagnostics. Reserve `run_experiment` for real scientific baselines, ablations, and transfer evaluations.
- **Inspecting remote files**:
  - When reading cloned repos or files created on a remote target (e.g. `gpu1`), pass `target="gpu1"` directly to `ls`, `read_file`, or `search_text` instead of dumping files with `sed` or `cat` via `execute`.
- **Background shell commands & package installs**:
  - On local targets, use `run_in_background` and poll live output with `check_process` (and `stop_process` if needed).
  - On remote SSH targets where `execute` is synchronous, always run long preprocessing, dataset download, or `pip install` scripts via `run_diagnostic(..., wait=False)` + `read_evidence` (or redirect logs to `./.tmp/<task>.log` and inspect with `tail`) instead of blocking synchronously on `execute`.

## 3. Clone Reference Source Code with `git` Before Coding From Scratch

- **Search & clone official code first**: Before re-implementing a baseline or reference paper solely from equations in a PDF/HTML, use `search_github` (and check URLs in the paper) to locate the official or well-cited implementation.
- **Clone into the workspace**: Pull the repository into `./third_party/<repo_name>` using shallow clone:
  ```bash
  mkdir -p third_party
  git clone --depth 1 <repo_url> third_party/<repo_name>
  ```
- **Verify key details from code**: Inspect the cloned repo for exact architectural details, time-embedding scales, loss weighting, EMA decay, and optimizer settings before adapting or writing your lightweight benchmark.
- **Fallback**: If the repository is unreachable or mismatched (e.g., ImageNet-256 only when you need CIFAR-10), document why and keep your adapted code inside the workspace, referencing the exact design choices from the paper/repo.

## 4. Literature-Driven Hypotheses & Post-Refutation Review

- **Ground initial hypotheses in papers**: Before writing training code, read the key reference papers and record concrete mechanisms/hypotheses in `record_note` rather than guessing from memory.
- **Mandatory literature pause after refutation**: Whenever a core hypothesis is refuted (`outcome="refuted"`) or two consecutive experiments fail to improve over the baseline, **do NOT immediately keep tweaking hyperparameters or adding ad-hoc patches**. Pause coding and use `find_papers` / `read_paper` to investigate *why* the failure occurs in the literature (e.g., failure modes, alternative formulations, or prior ablations) and formulate a literature-grounded next hypothesis.
