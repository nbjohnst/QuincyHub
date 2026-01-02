#!/usr/bin/env python3
import os
import time
import subprocess
import datetime
import traceback

# ========= CONFIGURATION =========
FOLDER_TO_WATCH = "/app/blob"         # Folder *inside the container*
CSV_FILENAME    = "pallet_log.csv"    # The CSV file to watch
POLL_INTERVAL   = 3                   # Seconds between checks
# =================================


def log(message):
    """Print log messages with a timestamp so they show up in Docker logs."""
    timestamp = datetime.datetime.utcnow().isoformat() + "Z"
    print(f"[WATCHER] {timestamp} - {message}", flush=True)


def run_script(script_name):
    """
    Run a Python script in the same folder.
    Example: run_script("csv_to_json.py")
    """
    log(f"Running {script_name}...")
    try:
        result = subprocess.run(
            ["python3", script_name],
            cwd=FOLDER_TO_WATCH,
            capture_output=True,
            text=True,
            check=True,
        )
        if result.stdout:
            log(f"{script_name} output:\n{result.stdout.strip()}")
        if result.stderr:
            log(f"{script_name} stderr:\n{result.stderr.strip()}")
        log(f"{script_name} finished successfully.")
    except subprocess.CalledProcessError as e:
        log(f"ERROR: {script_name} failed with exit code {e.returncode}")
        if e.stdout:
            log(f"{script_name} stdout:\n{e.stdout.strip()}")
        if e.stderr:
            log(f"{script_name} stderr:\n{e.stderr.strip()}")
    except Exception:
        log(f"Unexpected error while running {script_name}:")
        log(traceback.format_exc())


def watch_loop():
    csv_path = os.path.join(FOLDER_TO_WATCH, CSV_FILENAME)
    log(f"Starting watcher. Watching file: {csv_path}")
    last_mtime = None

    while True:
        try:
            if os.path.exists(csv_path):
                mtime = os.path.getmtime(csv_path)

                if last_mtime is None:
                    log(f"Detected {CSV_FILENAME} for the first time.")
                    last_mtime = mtime
                    log("Processing initial file...")
                    run_script("csv_to_json.py")
                    run_script("send_to_hub.py")

                elif mtime > last_mtime:
                    log(f"Change detected in {CSV_FILENAME} (mtime updated).")
                    last_mtime = mtime
                    run_script("csv_to_json.py")
                    run_script("send_to_hub.py")
            else:
                log(f"{CSV_FILENAME} not found yet. Still watching...")

        except Exception:
            log("Unexpected error in watcher loop:")
            log(traceback.format_exc())

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    log("Watcher starting up...")
    watch_loop()
