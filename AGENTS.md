# Repository task completion

When the automatic Git monitor is enabled, create `.auto-git/TASK-COMPLETE` only after all edits for the task are finished and all relevant checks have completed successfully. Create the marker as the final task action. Its exact contents must be `TASK-COMPLETE <task-id-or-random-nonce>` using 8–128 letters, digits, dots, underscores, colons or hyphens. Do not create it while edits or checks are still in progress. The monitor consumes the marker after processing, including a rejected batch; inspect `.auto-git/auto-git.log` for the outcome before starting another task.

If checks fail or a task is incomplete, do not create the marker. The monitor will not commit or push without it.
