"""Activate a tagged review API, or restore an earlier tag. Defaults to checks only."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "review-api"
LOGS = ROOT / "logs"
GIT = Path.home() / ".local/bin/git"
REPO = Path.home() / "git/elder-review-api.git"
HOST = os.environ.get("REVIEW_HOST", "127.0.0.1")
PORT = int(os.environ.get("REVIEW_PORT", "8010"))
MODEL = os.environ.get("REVIEW_MODEL", "Qwen3-VL-8B-Instruct-FP8")
SERVICE = [".venv/bin/python", "-m", "uvicorn", "app:app", "--app-dir", "review-api",
           "--host", HOST, "--port", str(PORT), "--no-proxy-headers"]
FILES = ("fence_regions.py", "app.py")


def record(message):
    entry = datetime.now().astimezone().isoformat(timespec="seconds") + " " + message
    print(entry, flush=True)
    with (LOGS / "review-release.log").open("a") as f:
        print(entry, file=f)


def read_tag(tag):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", tag):
        raise ValueError("Invalid tag")
    def git(*args):
        return subprocess.check_output([GIT, "--git-dir", REPO, *args])
    commit = git("rev-parse", "--verify", "refs/tags/" + tag + "^{commit}").decode().strip()
    files = {name: git("show", commit + ":review-api/" + name) for name in FILES}
    for name, blob in files.items():
        compile(blob, name, "exec")
    return commit, files


def verify_current(files):
    for name, blob in files.items():
        p = API / name
        if p.is_symlink() or p.read_bytes() != blob:
            raise RuntimeError(f"Live file differs from the expected source tag: {name}")


def listener():
    s = subprocess.check_output(["ss", "-Hlntp", "sport = :" + str(PORT)], text=True)
    if not s.strip():
        return None
    pids = re.findall(r"pid=(\d+)", s)
    if len(pids) != 1 or f"{HOST}:{PORT}" not in s:
        raise RuntimeError("Unexpected listener, aborting")
    pid = int(pids[0])
    proc = Path("/proc") / str(pid)
    cmd = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    if cmd != SERVICE or proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != ROOT:
        raise RuntimeError("Refuse to touch a different process")
    return pid


def health():
    headers = {"Authorization": "Bearer " + (API / "api-key").read_text().strip()}
    with httpx.Client(base_url=f"http://{HOST}:{PORT}", trust_env=False, timeout=5) as client:
        response = client.get("/health", headers=headers)
        response.raise_for_status()
        data = response.json()
        if data.get("status") != "ok" or data.get("model") != MODEL:
            raise RuntimeError("Unexpected health response")


def stop(pid):
    if listener() != pid:
        raise RuntimeError("Active listener changed")
    os.kill(pid, signal.SIGTERM)
    for _ in range(550):
        proc = Path("/proc") / str(pid)
        if not proc.exists() or (proc / "stat").read_text().split()[2] == "Z":
            return
        time.sleep(.1)
    raise RuntimeError("Graceful stop still pending, inspect process")


def start(files):
    if listener() is not None:
        raise RuntimeError("Port occupied")
    for name, blob in files.items():
        with tempfile.NamedTemporaryFile(dir=API, delete=False) as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, API / name)
    verify_current(files)
    with (LOGS / "review-api.log").open("ab") as log:
        p = subprocess.Popen(SERVICE, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=log, start_new_session=True, close_fds=True)
    for _ in range(100):
        if p.poll() is not None:
            raise RuntimeError(f"API exited with code {p.returncode}")
        if listener() == p.pid:
            health()
            return p.pid
        time.sleep(.1)
    p.terminate()
    p.wait(timeout=15)
    raise RuntimeError("API startup exceeded time limit")


def switch(args):
    before, old = read_tag(args.source)
    after, new = read_tag(args.target)
    verify_current(old)
    pid = listener()
    if pid is None:
        raise RuntimeError("No existing API listener")
    health()
    action = f"{args.source} ({before[:12]}) -> {args.target} ({after[:12]})"
    if not args.apply:
        print(f"Check passed: {action}, pid={pid}. No changes.")
        return
    if subprocess.check_output(["ss", "-Hnt", "state", "established", "sport = :" + str(PORT)]).strip():
        raise RuntimeError("API has active connections, retry when idle")
    record(f"BEGIN {action}, pid={pid}")
    stop(pid)
    try:
        new_pid = start(new)
    except BaseException:
        failed_pid = listener()
        if failed_pid:
            stop(failed_pid)
        restored = start(old)
        record(f"RESTORED {args.source}, pid={restored}")
        raise
    record(f"HEALTHY {action}, pid={new_pid}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--apply", action="store_true")
    with (LOGS / "review-release.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch(parser.parse_args())
