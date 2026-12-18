import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime

import requests
from apscheduler.schedulers.blocking import BlockingScheduler

from churn.training.status import read_status, write_status

RETRAIN_INTERVAL_MINUTES = int(os.getenv("RETRAIN_INTERVAL_MINUTES", 30 * 24 * 60))
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def wait_for(url, timeout=300):
    deadline = time.time() + timeout
    while True:
        try:
            requests.get(url, timeout=5)
            return
        except requests.RequestException:
            if time.time() > deadline:
                raise TimeoutError(f"{url} is not reachable")
            time.sleep(5)


def retraining_job():
    logging.info("Retraining started")
    result = subprocess.run([sys.executable, "-m", "churn.training.pipeline"])
    if result.returncode != 0:
        # A killed pipeline cannot report its own failure
        if (read_status() or {}).get("status") == "running":
            write_status("failed", reason=f"Training process stopped with exit code {result.returncode}")
        raise RuntimeError(f"Retraining failed with exit code {result.returncode}")
    logging.info("Retraining completed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="run retraining once and exit")
    args = parser.parse_args()

    if MLFLOW_URL.startswith("http"):
        wait_for(MLFLOW_URL)

    if args.once:
        retraining_job()
        return

    scheduler = BlockingScheduler()
    scheduler.add_job(
        retraining_job,
        "interval",
        minutes=RETRAIN_INTERVAL_MINUTES,
        max_instances=1,
        next_run_time=datetime.now(),
    )
    logging.info("Retraining every %d minutes", RETRAIN_INTERVAL_MINUTES)
    scheduler.start()


if __name__ == "__main__":
    main()
