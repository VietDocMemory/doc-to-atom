"""Back up committed SQuAD checkpoints directly from Molab to Google Drive."""

from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time


POLL_SECONDS = 180


def sha(data):
    return hashlib.sha256(data).hexdigest()


def log(message, **details):
    print(
        json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=message, **details)),
        flush=True,
    )


def save_state(state):
    tmp = STATE.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(state, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(STATE)


def drive_files():
    from gdrive_fsspec import GoogleDriveFileSystem
    from pydata_google_auth.cache import READ_WRITE

    if not Path(READ_WRITE._path).is_file():
        raise RuntimeError("Existing Molab Drive session needs authentication")
    return GoogleDriveFileSystem(
        use_listings_cache=False,
        skip_instance_cache=True,
        auth_kwargs={"use_local_webserver": False},
    ).files


def remote_file(files, file_id):
    return files.get(
        fileId=file_id,
        fields="id,name,size,md5Checksum,webViewLink,parents",
        supportsAllDrives=True,
    ).execute(num_retries=2)


def load_state():
    if not STATE.is_file():
        return {"records": {}, "last_drive_id": None}
    state = json.loads(STATE.read_text())
    if state.get("run") not in (None, RUN.relative_to(REPO).as_posix()):
        raise ValueError("Backup state belongs to a different run")
    if state.get("parent") not in (None, PARENT):
        raise ValueError("Backup state belongs to a different Drive folder")
    return state


def backup(files, state):
    from googleapiclient.http import MediaFileUpload

    if "pending" not in state:
        added = {}
        for path in sorted((RUN / "records").glob("*.jsonl")):
            if path.name in state["records"]:
                continue
            data = path.read_bytes()
            if json.loads(data)["record_id"] != path.stem:
                raise ValueError("Checkpoint identity mismatch: " + path.name)
            added[path.name] = data
        if not added:
            return
        new_hashes = {name: sha(value) for name, value in added.items()}
        manifest = {
            "previous_drive_file_id": state["last_drive_id"],
            "drive_folder_id": PARENT,
            "checkpoint_count": len(state["records"]) + len(new_hashes),
            "new_records": new_hashes,
            "model": json.loads((RUN / "session.json").read_text())["settings"]["model"],
            "dataset": "SQuAD v2",
            "split_source": "squad_v2_full_raw.jsonl",
            "total": 20233,
            "run": RUN.relative_to(REPO).as_posix(),
        }
        packed_manifest = json.dumps(manifest, sort_keys=True, indent=2).encode()
        archive = (
            WORK
            / f"squad-v2-qwen3-14b-auto-{manifest['checkpoint_count']:05d}-{sha(packed_manifest)[:12]}.zip"
        )
        tmp = archive.with_suffix(".tmp")
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as zipped:
            for name, value in added.items():
                zipped.writestr(f"{manifest['run']}/records/{name}", value)
            zipped.write(RUN / "session.json", f"{manifest['run']}/session.json")
            zipped.writestr("BACKUP_DELTA_MANIFEST.json", packed_manifest)
        with ZipFile(tmp) as zipped:
            if zipped.testzip() is not None or any(
                sha(zipped.read(f"{manifest['run']}/records/{n}")) != h
                for n, h in new_hashes.items()
            ):
                raise ValueError("Local ZIP verification failed")
        tmp.replace(archive)
        state["pending"] = {
            "name": archive.name,
            "records": new_hashes,
            "md5": hashlib.md5(archive.read_bytes()).hexdigest(),
            "size": archive.stat().st_size,
        }
        state["run"] = RUN.relative_to(REPO).as_posix()
        state["parent"] = PARENT
        save_state(state)

    pending = state["pending"]
    query = f"'{PARENT}' in parents and name = '{pending['name']}' and trashed = false"
    found = files.list(
        q=query, fields="files(id)", supportsAllDrives=True, includeItemsFromAllDrives=True
    ).execute(num_retries=2)["files"]
    if len(found) > 1:
        raise ValueError("More than one Drive file has the expected archive name")
    candidate = (
        found[0]
        if found
        else files.create(
            body={"name": pending["name"], "parents": [PARENT]},
            media_body=MediaFileUpload(
                str(WORK / pending["name"]), mimetype="application/zip", resumable=True
            ),
            fields="id",
            supportsAllDrives=True,
        ).execute(num_retries=2)
    )
    remote = remote_file(files, candidate["id"])
    if (int(remote["size"]), remote["md5Checksum"]) != (
        pending["size"],
        pending["md5"],
    ) or PARENT not in remote["parents"]:
        raise ValueError("Drive archive verification failed")
    state["records"].update(pending["records"])
    state["last_drive_id"] = remote["id"]
    state["last_drive_url"] = remote["webViewLink"]
    del state["pending"]
    save_state(state)
    log(
        "UPLOAD_VERIFIED",
        name=remote["name"],
        added=len(pending["records"]),
        count=len(state["records"]),
        md5=remote["md5Checksum"],
        url=remote["webViewLink"],
    )


def job_running():
    with (RUN / "run.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def checkpoint_backup_active(work: Path) -> bool:
    """Check whether this repo already has a backup worker."""
    with (work / "backup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def start_checkpoint_backup(repo: Path, run: Path, folder_id: str) -> Path:
    """Start a separate process after the annotation job acquires its run lock."""
    from pydata_google_auth.cache import READ_WRITE

    if not re.fullmatch(r"[A-Za-z0-9_-]+", folder_id):
        raise ValueError("Use the Google Drive folder ID")
    if not Path(READ_WRITE._path).is_file():
        raise RuntimeError("Connect Google Drive from the notebook before enabling backup")
    work = repo / "outputs/checkpoint_drive_backup"
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "backup.log"
    if checkpoint_backup_active(work):
        state_path = work / "state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            if state.get("parent") not in (None, folder_id):
                raise ValueError("A backup worker is using a different Google Drive folder")
        return log_path
    with log_path.open("ab") as stream:
        subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--repo",
                str(repo),
                "--run",
                str(run),
                "--drive-folder",
                folder_id,
            ],
            cwd=repo,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return log_path


def main():
    global REPO, RUN, WORK, STATE, PARENT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--drive-folder", required=True)
    args = parser.parse_args()
    REPO, RUN = args.repo.resolve(), args.run.resolve()
    RUN.relative_to(REPO)
    PARENT = args.drive_folder
    if not PARENT or not all(c.isascii() and (c.isalnum() or c in "_-") for c in PARENT):
        parser.error("--drive-folder must be a Google Drive folder ID")
    WORK = REPO / "outputs/checkpoint_drive_backup"
    WORK.mkdir(parents=True, exist_ok=True)
    STATE = WORK / "state.json"
    with (WORK / "backup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Checkpoint backup worker is already running")
        log("STARTED", pid=os.getpid(), interval_seconds=POLL_SECONDS)
        state = load_state()
        if any(
            sha((RUN / "records" / name).read_bytes()) != digest
            for name, digest in state["records"].items()
        ):
            raise ValueError("Previously backed-up checkpoint hashes no longer match this run")
        if (
            state["last_drive_id"]
            and PARENT not in remote_file(drive_files(), state["last_drive_id"])["parents"]
        ):
            raise ValueError("Previous checkpoint archive is outside the selected Drive folder")
        idle_since = None
        while True:
            try:
                active = job_running()
                if active:
                    idle_since = None
                elif idle_since is None:
                    idle_since = time.monotonic()
                files = drive_files()
                state = load_state()
                backup(files, state)
                if active is False and time.monotonic() - idle_since >= 900:
                    log("STOPPED_JOB_INACTIVE", count=len(state["records"]))
                    return
            except Exception as err:
                log("RETRY", error=type(err).__name__, status=getattr(err, "status_code", None))
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
