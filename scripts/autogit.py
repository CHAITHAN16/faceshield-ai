#!/usr/bin/env python3
"""Small Linux-native Git auto-commit/push service for FaceShield AI."""
from __future__ import annotations

import fcntl
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

ROOT = Path(__file__).resolve().parents[1]
QUIET_SECONDS = 5.0
PUSH_RETRY_SECONDS = 20.0
CHECKPOINT_RETRY_SECONDS = 15.0
GIT_TIMEOUT = 60
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local/state"))) / "faceshield-autogit"
STATE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = STATE_DIR / "autogit.log"

IGNORE_DIRS = {
    ".git", ".venv", "venv", "node_modules", ".next", ".turbo",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", "coverage", ".cache", "datasets", "checkpoints",
    "wandb",
}
IGNORE_NAMES = {".DS_Store", "Thumbs.db"}
IGNORE_SUFFIXES = {".swp", ".swo", ".tmp", ".part", ".lock", ".pyc"}
ALLOWED_ENV_EXAMPLES = {".env.example", ".env.sample", ".env.template"}
SECRET_FILENAME_SUFFIXES = {".pem", ".p12", ".pfx", ".key"}
SECRET_PATTERNS = [
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(rb"\bsk_live_[A-Za-z0-9]{16,}\b"),
    re.compile(
        rb"(?im)\b(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|"
        rb"client[_-]?secret|password|passwd)\b\s*[:=]\s*['\"]?"
        rb"([A-Za-z0-9_./+=:-]{16,})"
    ),
]
PLACEHOLDER_WORDS = (b"your_", b"your-", b"example", b"placeholder", b"changeme", b"change_me", b"change-this", b"change_this", b"dummy", b"replace", b"insert", b"set_me", b"<", b"${")

logger = logging.getLogger("faceshield-autogit")
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
file_handler = RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3)
file_handler.setFormatter(formatter)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.addHandler(stream_handler)

wake = threading.Event()
state_lock = threading.Lock()
last_change: float | None = None
stopping = threading.Event()


def mark_changed(reason: str) -> None:
    global last_change
    with state_lock:
        last_change = time.monotonic()
    wake.set()


def run_git(args: list[str], *, timeout: int = GIT_TIMEOUT, check: bool = False) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_SSH_COMMAND": "ssh -o BatchMode=yes -o ConnectTimeout=10",
        "GCM_INTERACTIVE": "Never",
    })
    result = subprocess.run(
        ["git", *args], cwd=ROOT, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )
    if check and result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or f"git {' '.join(args)} failed").strip())
    return result


def git_path(name: str) -> Path:
    result = run_git(["rev-parse", "--git-path", name], check=True)
    path = Path(result.stdout.strip())
    return path if path.is_absolute() else ROOT / path


def ignored_path(path: Path) -> bool:
    try:
        rel = path.resolve(strict=False).relative_to(ROOT)
    except ValueError:
        return True
    if any(part in IGNORE_DIRS for part in rel.parts):
        return True
    if path.name in IGNORE_NAMES or path.suffix.lower() in IGNORE_SUFFIXES:
        return True
    if path.name.endswith("~"):
        return True
    return False


def status_text() -> str:
    result = run_git(["status", "--porcelain=v1", "--untracked-files=all"], timeout=30)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "git status failed").strip())
    return result.stdout


def staged_paths() -> list[str]:
    result = run_git(["diff", "--cached", "--name-only", "-z"], timeout=30, check=True)
    return [item for item in result.stdout.split("\0") if item]


def is_placeholder(value: bytes) -> bool:
    lowered = value.lower()
    return any(word in lowered for word in PLACEHOLDER_WORDS)


def secret_findings(paths: list[str]) -> list[str]:
    findings: list[str] = []
    for name in paths:
        rel = Path(name)
        base = rel.name.lower()
        if base.startswith(".env") and base not in ALLOWED_ENV_EXAMPLES:
            findings.append(f"{name}: environment/secret file name is blocked")
            continue
        if base in {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "credentials", "credentials.json"}:
            findings.append(f"{name}: credential/private-key filename is blocked")
            continue
        if rel.suffix.lower() in SECRET_FILENAME_SUFFIXES:
            findings.append(f"{name}: private-key/certificate filename is blocked")
            continue
        full = ROOT / rel
        if not full.exists() or not full.is_file() or full.is_symlink():
            continue
        try:
            if full.stat().st_size > 5_000_000:
                findings.append(f"{name}: file is over 5 MB; automatic commit blocked for review")
                continue
            data = full.read_bytes()
        except OSError as exc:
            findings.append(f"{name}: cannot inspect file ({exc})")
            continue
        if b"\0" in data:
            continue
        for pattern in SECRET_PATTERNS:
            match = pattern.search(data)
            if not match:
                continue
            candidate = match.group(1) if match.lastindex else match.group(0)
            if is_placeholder(candidate):
                continue
            findings.append(f"{name}: possible hard-coded secret detected")
            break
    return findings


def snapshot_index() -> tuple[Path, Path | None]:
    index = git_path("index")
    if not index.exists():
        return index, None
    fd, backup_name = tempfile.mkstemp(prefix="faceshield-autogit-index-", dir=index.parent)
    os.close(fd)
    backup = Path(backup_name)
    shutil.copy2(index, backup)
    return index, backup


def restore_index(index: Path, backup: Path | None) -> None:
    if backup is None:
        index.unlink(missing_ok=True)
    elif backup.exists():
        os.replace(backup, index)


def discard_index_backup(backup: Path | None) -> None:
    if backup is not None:
        backup.unlink(missing_ok=True)


def checkpoint() -> str:
    """Return done, retry, or blocked."""
    try:
        before = status_text()
    except Exception as exc:
        logger.error("Cannot inspect working tree: %s", exc)
        return "retry"
    if not before.strip():
        return "done"

    branch = run_git(["branch", "--show-current"], timeout=15)
    if branch.returncode != 0 or branch.stdout.strip() != "main":
        logger.error("Safety stop: current branch is not main; no automatic commit made")
        return "blocked"

    check = run_git(["diff", "--check"], timeout=30)
    if check.returncode != 0:
        logger.error("Checkpoint blocked: git diff --check failed: %s", (check.stderr or check.stdout).strip())
        return "blocked"

    try:
        index, backup = snapshot_index()
    except Exception as exc:
        logger.error("Cannot snapshot Git index safely: %s", exc)
        return "retry"

    try:
        added = run_git(["add", "-A", "--", "."], timeout=60)
        if added.returncode != 0:
            restore_index(index, backup)
            discard_index_backup(backup)
            logger.error("git add failed; existing index restored: %s", (added.stderr or added.stdout).strip())
            return "retry"

        staged_check = run_git(["diff", "--cached", "--check"], timeout=30)
        if staged_check.returncode != 0:
            restore_index(index, backup)
            discard_index_backup(backup)
            logger.error("Checkpoint blocked: staged diff check failed: %s", (staged_check.stderr or staged_check.stdout).strip())
            return "blocked"

        paths = staged_paths()
        if not paths:
            discard_index_backup(backup)
            return "done"
        findings = secret_findings(paths)
        if findings:
            restore_index(index, backup)
            discard_index_backup(backup)
            logger.error("Checkpoint blocked by secret-safety scan; no files committed: %s", " | ".join(findings))
            return "blocked"

        # Re-check the branch immediately before committing.
        branch = run_git(["branch", "--show-current"], timeout=15)
        if branch.returncode != 0 or branch.stdout.strip() != "main":
            restore_index(index, backup)
            discard_index_backup(backup)
            logger.error("Safety stop: branch changed before commit; index restored")
            return "blocked"

        message = "chore: autosync " + datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        committed = run_git(["commit", "-m", message], timeout=60)
        if committed.returncode != 0:
            # Keep the staged snapshot available for inspection/retry.
            discard_index_backup(backup)
            logger.error("git commit failed; staged changes preserved: %s", (committed.stderr or committed.stdout).strip())
            return "retry"
        discard_index_backup(backup)
        short_sha = run_git(["rev-parse", "--short", "HEAD"], timeout=15).stdout.strip()
        logger.info("COMMIT created: %s (%s changed paths)", short_sha, len(paths))
        return "done"
    except subprocess.TimeoutExpired:
        discard_index_backup(backup)
        logger.error("Git command timed out; will retry after the retry interval")
        return "retry"
    except Exception as exc:
        discard_index_backup(backup)
        logger.exception("Unexpected checkpoint error: %s", exc)
        return "retry"


def push() -> bool:
    result = run_git(["push", "--porcelain", "origin", "main"], timeout=45)
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode == 0:
        if "up to date" in output.lower():
            logger.info("PUSH no-op: origin/main was already up to date%s", f" ({output})" if output else "")
        else:
            logger.info("PUSH successful: origin/main updated%s", f" ({output})" if output else "")
        return True
    lower = output.lower()
    if "non-fast-forward" in lower or "fetch first" in lower or "rejected" in lower:
        logger.error("PUSH rejected because origin/main has diverged. No force-push attempted. Resolve remote divergence before automatic push can resume: %s", output)
    else:
        logger.warning("PUSH failed; will retry in %.0f seconds: %s", PUSH_RETRY_SECONDS, output or f"exit {result.returncode}")
    return False


class ChangeHandler(FileSystemEventHandler):
    def __init__(self) -> None:
        super().__init__()
        self.observer: Observer | None = None
        self._scheduled: set[str] = set()
        self._schedule_lock = threading.Lock()

    def add_directory_tree(self, start: Path) -> None:
        if ignored_path(start) or not start.is_dir():
            return
        for current, dirs, _files in os.walk(start):
            dirs[:] = [name for name in dirs if name not in IGNORE_DIRS]
            directory = Path(current)
            if ignored_path(directory):
                dirs[:] = []
                continue
            key = str(directory)
            with self._schedule_lock:
                if key in self._scheduled:
                    continue
                self._scheduled.add(key)
            try:
                assert self.observer is not None
                # Non-recursive watches let us exclude .venv, node_modules, .git, etc.
                self.observer.schedule(self, key, recursive=False)
            except Exception as exc:
                logger.warning("Could not watch directory %s: %s", key, exc)

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.event_type not in {"created", "modified", "deleted", "moved", "closed"}:
            return
        paths = [getattr(event, "src_path", "")]
        dest = getattr(event, "dest_path", "")
        if dest:
            paths.append(dest)
        for raw in paths:
            if raw and not ignored_path(Path(raw)):
                if event.is_directory and event.event_type in {"created", "moved"}:
                    self.add_directory_tree(Path(raw))
                mark_changed(event.event_type)
                return


def self_test() -> int:
    # Assemble synthetic test values at runtime so the scanner does not mistake
    # its own test fixtures for credentials embedded in this source file.
    tests = {
        "blocks private key": (b"-----BEGIN " + b"PRIVATE KEY-----", True),
        "blocks GitHub token": (b"ghp_" + b"A" * 36, True),
        "allows placeholder": (b"API" + b"_KEY=your_example_placeholder_value", False),
        "blocks AWS access key": (b"AKIA" + b"1234567890ABCDEF", True),
    }
    for label, (data, expected) in tests.items():
        detected = any(pattern.search(data) for pattern in SECRET_PATTERNS)
        if label == "allows placeholder":
            match = SECRET_PATTERNS[-1].search(data)
            detected = bool(match and not is_placeholder(match.group(1)))
        if detected != expected:
            print(f"FAIL: {label}")
            return 1
        print(f"PASS: {label}")

    # Regression check: the automation source must not flag its own synthetic fixtures.
    findings = secret_findings(["scripts/autogit.py"])
    if findings:
        print("FAIL: Auto-Git source self-scan: " + " | ".join(findings))
        return 1
    print("PASS: Auto-Git source passes its own secret scan")
    print("Auto-Git v2 safety self-test passed")
    return 0


def main() -> int:
    global last_change
    if "--self-test" in sys.argv:
        return self_test()

    lock_path = STATE_DIR / "service.lock"
    lock_file = lock_path.open("w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.error("Another FaceShield Auto-Git instance already holds the service lock")
        return 2

    if not (ROOT / ".git").exists():
        logger.error("Repository metadata not found at %s", ROOT)
        return 2
    branch = run_git(["branch", "--show-current"], timeout=15)
    remote = run_git(["remote", "get-url", "origin"], timeout=15)
    if branch.returncode != 0 or branch.stdout.strip() != "main" or remote.returncode != 0:
        logger.error("Startup safety check failed: expected branch main and remote origin")
        return 2

    def request_stop(signum, _frame):
        logger.info("Shutdown signal received; stopping watcher")
        stopping.set()
        wake.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    observer = Observer()
    handler = ChangeHandler()
    handler.observer = observer
    handler.add_directory_tree(ROOT)
    observer.start()
    logger.info("Auto-Git v2 started: root=%s branch=main debounce=%.0fs; independent of Codex and VS Code", ROOT, QUIET_SECONDS)

    # On startup, process pending work automatically and also push any already-created local commits.
    try:
        if status_text().strip():
            mark_changed("startup-pending-changes")
            logger.info("Pending working-tree changes found; checkpoint scheduled")
    except Exception as exc:
        logger.error("Startup status check failed: %s", exc)
    next_push = time.monotonic()
    next_checkpoint_retry: float | None = None

    try:
        while not stopping.is_set():
            wake.wait(timeout=0.5)
            wake.clear()
            now = time.monotonic()

            # Retry a previous local commit push independently of new file events.
            if now >= next_push:
                try:
                    if not push():
                        next_push = now + PUSH_RETRY_SECONDS
                    else:
                        next_push = float("inf")
                except subprocess.TimeoutExpired:
                    logger.warning("Push timed out; retrying in %.0f seconds", PUSH_RETRY_SECONDS)
                    next_push = now + PUSH_RETRY_SECONDS
                except Exception as exc:
                    logger.warning("Push attempt failed; retrying in %.0f seconds: %s", PUSH_RETRY_SECONDS, exc)
                    next_push = now + PUSH_RETRY_SECONDS

            if next_checkpoint_retry is not None and now >= next_checkpoint_retry:
                with state_lock:
                    if last_change is None:
                        last_change = time.monotonic() - QUIET_SECONDS
                next_checkpoint_retry = None

            should_checkpoint = False
            with state_lock:
                if last_change is not None and now - last_change >= QUIET_SECONDS:
                    last_change = None
                    should_checkpoint = True
            if should_checkpoint:
                result = checkpoint()
                if result == "retry":
                    next_checkpoint_retry = time.monotonic() + CHECKPOINT_RETRY_SECONDS
                elif result == "done":
                    # A checkpoint may have created a commit. Push immediately; retries continue if needed.
                    try:
                        if not push():
                            next_push = time.monotonic() + PUSH_RETRY_SECONDS
                        else:
                            next_push = float("inf")
                    except Exception as exc:
                        logger.warning("Immediate push failed; retrying in %.0f seconds: %s", PUSH_RETRY_SECONDS, exc)
                        next_push = time.monotonic() + PUSH_RETRY_SECONDS
    finally:
        observer.stop()
        observer.join(timeout=10)
        logger.info("Auto-Git v2 stopped")
        lock_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
