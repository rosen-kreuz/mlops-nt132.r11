import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime

import requests
from apscheduler.schedulers.blocking import BlockingScheduler

from churn.registry.production import production_version

RETRAIN_INTERVAL_MINUTES = int(os.getenv("RETRAIN_INTERVAL_MINUTES", 30 * 24 * 60))
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
SERVICES = {
    "api": "http://api:8000",
    "monitor": "http://monitor:8001",
}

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


def reload_services():
    for name, url in SERVICES.items():
        response = requests.post(f"{url}/admin/reload-production", timeout=30)
        response.raise_for_status()
        logging.info("%s reloaded: version %s", name, response.json()["version"])


def retraining_job():
    logging.info("Retraining started")
    before = production_version()
    subprocess.run([sys.executable, "-m", "churn.training.pipeline", "--auto-promote"], check=True)
    after = production_version()
    logging.info("Retraining completed")
    if after is None or after == before:
        logging.info("Production model unchanged, services not reloaded")
        return
    reload_services()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="run retraining once and exit")
    args = parser.parse_args()

    if MLFLOW_URL.startswith("http"):
        wait_for(MLFLOW_URL)
    for url in SERVICES.values():
        wait_for(url)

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
