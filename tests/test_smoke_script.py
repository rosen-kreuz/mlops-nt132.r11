import subprocess
import sys
from pathlib import Path


def test_smoke_script_starts_without_a_stack():
    script = Path(__file__).resolve().parents[1] / "scripts" / "smoke_test.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"], capture_output=True, text=True, check=True
    )
    assert "--monitor" in result.stdout
