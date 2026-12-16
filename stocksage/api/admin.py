"""Operator commands. Run on the host as the service owner."""

import argparse
import getpass
import json
import logging
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .schemas import Login
from .store import HASHER, db, home, init


def create(username, password):
    login = Login(username=username, password=password)
    if len(login.password.strip()) < 15:
        raise ValueError("Use a passphrase of at least 15 characters.")
    init()
    with db() as c:
        c.execute("INSERT INTO users VALUES(?,?)", (login.username, HASHER.hash(login.password)))


def setup():
    print("Create a private StockSage account on this computer.")
    user = input("Username: ").strip()
    password = getpass.getpass("Passphrase (15+ characters): ")
    if password != getpass.getpass("Confirm passphrase: "):
        raise SystemExit("Passphrases differ.")
    try:
        create(user, password)
    except sqlite3.IntegrityError:
        raise SystemExit("Account already exists.") from None
    except ValueError:
        raise SystemExit(
            "Use letters, digits, dots, hyphens or underscores in the username and a 15+ character passphrase."
        ) from None


def transfer(source: Path, destination: Path, restore=False):
    """Offline copy to a fresh sibling, with database and report checks."""
    source, destination = source.resolve(), destination.resolve()
    if (
        destination.exists()
        or destination.is_relative_to(source)
        or not (source / "jobs.sqlite").is_file()
    ):
        raise ValueError(
            "Require an existing database and a new destination outside its directory."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        stage = Path(folder) / "copy"
        stage.mkdir(mode=0o700)
        with (
            closing(sqlite3.connect(source / "jobs.sqlite")) as src,
            closing(sqlite3.connect(stage / "jobs.sqlite")) as dst,
        ):
            src.backup(dst)
            if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Database integrity check failed.")
            if dst.execute("SELECT 1 FROM jobs WHERE status='RUNNING'").fetchone():
                raise ValueError("Wait for running jobs to finish.")
            dst.execute("DELETE FROM sessions")
            dst.execute("DELETE FROM heartbeat")
            if restore:
                dst.execute(
                    "UPDATE jobs SET status='FAILED',error='RESTORED' WHERE status='QUEUED'"
                )
            for rid, status, hashes in dst.execute("SELECT run_id,status,hashes FROM jobs"):
                if len(rid) != 32 or not rid.isalnum():
                    raise ValueError("Invalid job identifier")
                path = source / rid
                if path.is_dir():
                    if path.is_symlink() or any(f.is_symlink() for f in path.rglob("*")):
                        raise ValueError("Unexpected link in run")
                    shutil.copytree(path, stage / rid)
                if status == "COMPLETED":
                    for name, expected in json.loads(hashes).items():
                        if Path(name).name != name:
                            raise ValueError("Invalid artifact")
                        with (stage / rid / name).open("rb") as f:
                            if file_digest(f, "sha256").hexdigest() != expected:
                                raise ValueError("Artifact integrity check failed")
            dst.commit()
        stage.rename(destination)


def check():
    try:
        with urlopen("http://127.0.0.1:8000/health/ready", timeout=3) as response:
            if json.load(response)["status"] != "ready":
                return "unavailable"
        with db() as c:
            if c.execute(
                "SELECT 1 FROM jobs WHERE status='FAILED' AND created_at>? LIMIT 1",
                (datetime.fromtimestamp(time.time() - 3600, UTC).isoformat(),),
            ).fetchone():
                return "recent job failures"
        if shutil.disk_usage(home()).free < 1024**3:
            return "low disk space"
    except (OSError, sqlite3.Error, URLError, ValueError, KeyError):
        return "unavailable"
    return "ready"


def monitor(interval=60):
    previous = None
    while True:
        status = check()
        if status != previous:
            stamp = datetime.now(UTC).isoformat()
            logging.getLogger(__name__).log(
                logging.INFO if status == "ready" else logging.ERROR, "%s %s", stamp, status
            )
            with (home() / "alerts.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps({"utc": stamp, "status": status}) + "\n")
            previous = status
        time.sleep(interval)


def local():
    init()
    with db() as c:
        empty = c.execute("SELECT 1 FROM users LIMIT 1").fetchone() is None
    if empty:
        setup()
    if not (Path(__file__).resolve().parents[2] / "web/dist/index.html").is_file():
        raise SystemExit("Run npm --prefix web run build first.")
    children = []
    try:
        for args in (
            ["stocksage.api.jobs"],
            ["uvicorn", "stocksage.api.app:app", "--no-access-log", "--no-proxy-headers"],
            ["stocksage.api.admin", "monitor"],
        ):
            children.append(subprocess.Popen([sys.executable, "-m", *args]))
        print("Open http://127.0.0.1:8000 after startup. Press Ctrl+C to stop.", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit("A service stopped unexpectedly. Check the service logs.")
    except KeyboardInterrupt:
        print("Stopping StockSage.")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("create-user", "local", "monitor", "check"):
        sub.add_parser(action)
    for action in ("backup", "restore"):
        sub.add_parser(action).add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "backup":
        transfer(home(), args.path)
    elif args.command == "restore":
        transfer(args.path, home(), restore=True)
    elif args.command == "check":
        status = check()
        print(status)
        return int(status != "ready")
    elif args.command == "monitor":
        init()
        time.sleep(10)
        monitor()
    elif args.command == "create-user":
        setup()
    else:
        local()
    return 0


if __name__ == "__main__":
    sys.exit(main())
