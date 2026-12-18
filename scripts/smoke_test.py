"""End-to-end check of a running stack. Uses only the Python standard library."""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

CUSTOMER = {
    "Age": 35,
    "Tenure": 24,
    "Usage_Frequency": 20,
    "Support_Calls": 2,
    "Payment_Delay": 0,
    "Subscription_Type": "Basic",
    "Contract_Length": "Monthly",
    "Total_Spend": 500,
    "Last_Interaction": 5,
}


def call(method, url, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except OSError as e:
        return None, str(e)


def wait_for_model(api, timeout):
    deadline = time.time() + timeout
    while True:
        status, _ = call("GET", f"{api}/health")
        if status == 200:
            return True
        if time.time() > deadline:
            return False
        print(f"  waiting for a production model, use 'make approve VERSION=N' with the version from Grafana ({int(deadline - time.time())}s left)...")
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--monitor", default="http://localhost:8001")
    parser.add_argument("--mlflow", default="http://localhost:5000")
    parser.add_argument("--prometheus", default="http://localhost:9090")
    parser.add_argument("--grafana", default="http://localhost:3000")
    parser.add_argument("--wait", type=int, default=900, help="seconds to wait for the first model")
    args = parser.parse_args()

    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail[:200]}" if not ok and detail else ""))
        return ok

    for name, url in [
        ("MLflow", f"{args.mlflow}/health"),
        ("Prometheus", f"{args.prometheus}/-/ready"),
        ("Grafana", f"{args.grafana}/api/health"),
    ]:
        status, body = call("GET", url)
        check(name, status == 200, body)

    check("Production model loaded", wait_for_model(args.api, args.wait))

    status, body = call("POST", f"{args.api}/predict", CUSTOMER)
    prediction_id = json.loads(body).get("prediction_id") if status == 200 else None
    check("POST /predict", prediction_id is not None, body)

    if prediction_id:
        status, body = call("POST", f"{args.api}/feedback", {"prediction_id": prediction_id, "actual": 1})
        check("POST /feedback", status == 200, body)

    status, body = call("GET", f"{args.monitor}/health")
    check("Monitor", status == 200, body)

    status, body = call("GET", f"{args.monitor}/metrics", timeout=30)
    check("Drift metrics", status == 200 and "drift_risk_level" in body, body)

    status, body = call("GET", f"{args.prometheus}/api/v1/targets")
    targets = json.loads(body)["data"]["activeTargets"] if status == 200 else []
    down = [t["labels"]["job"] for t in targets if t["health"] != "up"]
    check("Prometheus targets up", bool(targets) and not down, f"down: {down}")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
