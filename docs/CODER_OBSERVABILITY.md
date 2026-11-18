# Researcher visibility of Coder activity

Coder activity is a core-owned, persistent event history. The default OpenHands
adapter records public tool arguments and observations, public messages/errors,
terminal output while a command is running, and workspace file metadata changes.
The Researcher receives bounded current-state notices before each model call and
can retrieve the complete tool history through explicit read-only tools.

## Read and supervise

- `poll_coding_tasks`: task state, self-reported steps, recent observed events,
  last execution result, last activity/progress timestamps, workspace location,
  and the ten largest observed files with sizes. `workspace_file_count` is the
  total observed file count; this summary is not the full inventory.
- `read_coding_events(task_ids?, after_cursor=0, limit=10)`: ordered incremental
  event summaries and their `event_id`s. Follow `next_cursor` while `has_more` is
  true. Pages also have a character budget so normal responses fit the research
  context; asking for a large limit does not discard the remaining events.
- `read_coding_event(event_id, offset=0, max_chars=8000)`: exact public event JSON,
  including full commands, edit arguments and execution output. Follow
  `next_offset` until it is null. Summaries can be shortened; stored details are
  not shortened.
- `inspect_coding_workspace(task_id, file_path?)`: existing full workspace/file
  inspection, including hidden data directories and binary file metadata.
- `wait_for_coding_tasks(..., wake_on="progress", after_cursor=cursor,
  min_progress_seconds=30)`: wake for execution results, errors, terminal output,
  public messages or file changes. `wake_on="activity"` also includes tool starts.
  Routine updates are batched by the requested minimum; errors bypass that delay.
  Task completion, cancellation and budget exhaustion also end the wait.

For compatibility, `wake_on="any"` remains the default and waits for a task to
finish; `"all"` waits for all targets. Researcher instructions explicitly recommend
`"progress"` for supervision. SDK terminal screens are sampled approximately once
per second; workspace sizes/mtimes approximately every two seconds. These producer
intervals are distinct from the Researcher's configurable wakeup batching interval.

Keep the last **read** cursor, not just the latest available watermark:

```python
page = read_coding_events(task_ids=["sift-data"], after_cursor=cursor)
cursor = page["next_cursor"]
# Drain further pages when page["has_more"] is true.
waited = wait_for_coding_tasks(
    task_ids=["sift-data"], wake_on="progress", after_cursor=cursor,
    timeout_seconds=300, min_progress_seconds=30,
)
cursor = waited["activity"]["next_cursor"]
# Again drain further pages if needed; inspect large events with read_coding_event.
```

`activity_cursor` / `latest_cursor` indicate available history, not that the model
has consumed it. Automatic notice cursors are maintained separately from explicit
history reads. Current-state notices include observed file sizes even when an old
self-reported step still says “network probe”. Before cancelling/restarting, inspect
the latest actual results and files and reuse existing artifacts.

## Storage and module replacement

History is stored at
`<workspace>/.research_modules/core/coding/activity.sqlite3`, keyed by run and a
stable producer event key. Duplicate producer events are idempotent. Histories
remain readable after a process restart, and tools scope reads to the current
study with `code.read` permissions. Full SDK completion requests and private model
reasoning are not part of this public activity interface.

Replacement providers do not need new required contract operations. They can
participate through the existing `report_coding_progress` callback:

```python
report_coding_progress({"events": [{
    "key": "attempt-id:tool-result:17",  # stable within this attempt
    "type": "tool_result",
    "summary": {"tool": "terminal", "exit_code": 0, "output": "base ready"},
    "details": {"command": "python acquire.py", "stdout": complete_output},
}]})
```

The OpenHands bridge emits these events automatically. The native fallback emits
tool inputs/results and file changes as well. Providers without detailed telemetry
continue to offer their previous task/completion information.

Workspace observation uses stat metadata, not repeated full-file hashing, and
includes `.refs/` and binary data. Git, virtual environments, dependency caches
and Harness internal state are excluded. File samples can coalesce multiple
writes; they are progress observations, not an operating-system audit of every
filesystem operation. Terminal screen streaming is best effort for the installed
SDK backend; complete tool observations are retained when available. Output that
the command itself buffers or redirects is only visible when it reaches a screen
or an inspected file.

Long waits recheck the shared call/time budget and request cancellation when the
budget is exhausted, rather than waiting for another main-model turn. An already
in-flight SDK request may still complete during cancellation.

## Validation

`tests/test_coder_visibility.py` exercises full-detail pagination and persistence,
study isolation, metadata-only hidden binary growth, streaming before completion,
both default native and compatibility adapters, stale-step supervision, immediate
error wakeups, automatic notices and budget checks during long waits.

The following additional check uses the real installed OpenHands terminal and
PowerShell/subprocess backend without making a model/API request:

```powershell
.module_envs\openhands\Scripts\python.exe -X utf8 scripts/check_coder_visibility.py --run-root runs/coder-visibility-check
```

These checks establish observability behavior. They do not establish that a
Researcher will make correct scientific decisions or complete autonomous research.
