# FaceShield AI

FaceShield AI is an experimental image-protection research project. The current backend supports image inspection; adversarial protection remains under development.

## Automatic Git monitor (Windows PowerShell)

Start from the repository root:

```powershell
.\scripts\auto-git.ps1
```

The monitor watches for a configurable quiet period (20 seconds by default) and processes only a completed task. After all task edits and relevant checks pass, Codex creates `.auto-git/TASK-COMPLETE` with contents such as `TASK-COMPLETE task-20261216-abc12345` as its final task action. The monitor consumes that marker after processing, including when it rejects the batch. Read `.auto-git/auto-git.log` for results. Copy `scripts/auto-git-config.example.json` to `scripts/auto-git-config.json` to use custom settings.

For a dry run, use `.\scripts\auto-git.ps1 -DryRun`. This detects completed batches and runs checks, but does not stage, commit, or push. Stop the monitor at any time by creating `.auto-git/STOP`; it exits without processing further batches. Remove that marker to start it again.

Use `-QuietSeconds 45` to change the quiet period and `-PollSeconds 3` to change polling. Successful processing requires branch `main`, remote `origin`, passing backend/frontend checks where applicable, safe staged content, and a remote branch that can be fast-forwarded. Failed checks or an unsafe/diverged remote leave changes and any created local commit in place and do not force push.
Automatic Git publishing workflow verification.
