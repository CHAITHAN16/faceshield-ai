# Repository task completion

When the Codex Auto Git Stop hook is installed, do not create `.auto-git/TASK-COMPLETE` or `.auto-git/TASK-PATHS` yourself. Only after all task edits, relevant checks, and diff review are complete, include this exact block in the final response with the task's intended repository-relative paths, one per line:

```text
AUTOGIT-COMMIT: BEGIN
path/to/changed-file
AUTOGIT-COMMIT: END
```

The Codex lifecycle hook marks the repository active on session start and each submitted prompt. The Stop hook converts that explicit completed-task handoff into the monitor's ignored task manifest and completion marker, then releases only that session's active guard. Incomplete turns keep the guard active; session end releases it. The monitor waits until there are no active Codex sessions and the configured quiet period has elapsed, then reruns relevant checks, validates safe paths and content, checks branch and remote history, and commits/pushes only the listed paths. Do not include unrelated changes. Never emit the handoff block for progress updates, incomplete work, failed checks, or unreviewed changes. If the Stop hook is unavailable, omit the block and report that automatic publishing was not triggered.

The hook event means a Codex turn is stopping; by itself it does not prove a task is complete. The explicit block is the completion decision. If checks fail or the task is incomplete, no block means no automatic commit or push. Inspect `.auto-git/auto-git.log` for the outcome before starting another task.

The task manifest is path-based: Git stages the entire listed file, not selected lines. Include a path only when every pending change in that file belongs to this completed task. If a file also contains earlier or unrelated edits, leave it out and do not claim the batch is fully isolated until that file can be reviewed and separated safely.

Before handing off, confirm the list against `git status --short` and ensure no unrelated paths are already staged; Auto Git rejects batches when the index contains pre-existing staged changes.

In the completion block, list each exact path relative to the repository root, one per line. Use file paths as Git reports them; do not substitute absolute paths, directories, or glob patterns.
