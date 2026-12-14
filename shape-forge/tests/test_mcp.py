import subprocess
import sys
from pathlib import Path


def test_the_sculta_mcp_server_lists_its_tools_and_evaluates():
    smoke = Path(__file__).resolve().parents[1] / "tools" / "mcp_smoke.py"
    r = subprocess.run([sys.executable, str(smoke)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
