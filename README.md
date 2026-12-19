# FaceShield AI

FaceShield AI is an experimental image-protection research project. The current backend supports image inspection; adversarial protection remains under development.

## Automatic Git monitor (PowerShell 7)

On Ubuntu/Linux, start from the repository root with:

```bash
pwsh -NoProfile -File ./scripts/auto-git.ps1
```

On Windows PowerShell 7:

```powershell
.\scripts\auto-git.ps1
```

The monitor loads `scripts/auto-git-config.json`. This repository's configuration runs backend pytest, frontend lint, and the frontend production build for matching changes. It targets branch `main` and remote `origin`. The monitor watches for a configurable quiet period (20 seconds by default) and acts only after a task is marked complete. After a development task is finished and its checks have passed, Codex creates `.auto-git/TASK-COMPLETE` with contents such as `TASK-COMPLETE task-20261216-abc12345` as its final task action. The monitor validates the marker, scans and validates the eligible changes, then commits and pushes only if all checks and remote-history protections pass. Failed checks, detected secrets, staged-index conflicts, or an advanced/diverged remote block the push. The marker is consumed after processing, including when a batch is rejected. Read `.auto-git/auto-git.log` for the outcome.

Codex triggers the workflow by writing `.auto-git/TASK-PATHS` with the repository relative paths for that task (one path per line), then writing the valid `.auto-git/TASK-COMPLETE` marker only after completing the task and passing its relevant checks. The monitor stages only those listed paths, validates that each is currently eligible, and leaves other working-tree changes untouched. Both files are consumed after processing. Do not include unrelated paths in the manifest.

For a dry run, use `.\scripts\auto-git.ps1 -DryRun`. This detects completed batches and runs checks, but does not stage, commit, or push. Stop the monitor at any time by creating `.auto-git/STOP`; it exits without processing further batches. Remove that marker to start it again.

Use `-QuietSeconds 45` to change the quiet period and `-PollSeconds 3` to change polling. Successful processing requires branch `main`, remote `origin`, passing backend/frontend checks where applicable, safe staged content, and a remote branch that can be fast-forwarded. Failed checks or an unsafe/diverged remote leave changes and any created local commit in place and do not force push.
Automatic Git publishing workflow verification.
