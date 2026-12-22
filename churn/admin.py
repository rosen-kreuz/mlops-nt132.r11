"""Local operator authentication shared by the scheduler, API and Monitor."""
import os
import secrets

import requests
from fastapi import Header, HTTPException
from filelock import FileLock

from churn.config import artifact_dir


def admin_headers():
    path = artifact_dir / ".admin-token"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as output:
                output.write(secrets.token_urlsafe(32))
        token = path.read_text(encoding="ascii").strip()
    if not token:
        raise RuntimeError("Empty admin token")
    return {"Authorization": f"Bearer {token}"}


def require_admin(authorization: str = Header(default="")):
    if not authorization or not secrets.compare_digest(
        authorization.encode(), admin_headers()["Authorization"].encode()
    ):
        raise HTTPException(401, "Admin token required", headers={"WWW-Authenticate": "Bearer"})


if __name__ == "__main__":
    url = os.getenv("API_URL", "http://api:8000")
    response = requests.post(f"{url}/admin/rollback_and_load", headers=admin_headers(), timeout=30)
    print(response.text)
    response.raise_for_status()
