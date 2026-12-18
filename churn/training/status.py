import json
import os
from datetime import datetime, timezone

from filelock import FileLock

from churn.config import training_status


def decision_lock():
    # The scheduled job and manual commands share the artifacts volume.
    training_status.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(training_status.with_suffix(".lock"))


def read_status():
    try:
        with open(training_status, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_status(status, **details):
    training_status.parent.mkdir(parents=True, exist_ok=True)
    record = {"status": status, "updated_at": datetime.now(timezone.utc).timestamp(), **details}

    # Monitor may read the file at any time, so replace it in one step
    temporary = training_status.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4)
    os.replace(temporary, training_status)


def update_status(version, status):
    record = read_status()
    if record and record.get("version") == str(version):
        record.pop("updated_at")
        write_status(**{**record, "status": status})
