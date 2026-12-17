"""Smoke-test the Sculta MCP server over stdio: initialize, list tools, run one eval. Prints the tool names."""
import json, subprocess, sys, shutil
from pathlib import Path

srv = Path(__file__).resolve().parents[1] / "node_modules" / "sculta-3d" / "bin" / "sculta-mcp.mjs"
p = subprocess.Popen([shutil.which("node"), str(srv)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, encoding="utf-8")
def rpc(i, method, params=None):
    msg = {"jsonrpc": "2.0", "id": i, "method": method}
    if params is not None: msg["params"] = params
    p.stdin.write(json.dumps(msg) + "\n"); p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line: raise SystemExit("server closed: " + p.stderr.read()[-500:])
        r = json.loads(line)
        if r.get("id") == i: return r
try:
    rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "1"}})
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"); p.stdin.flush()
    tools = [t["name"] for t in rpc(2, "tools/list")["result"]["tools"]]
    print("tools:", tools)
    r = rpc(3, "tools/call", {"name": "eval", "arguments": {"code": "b = box(1, 2, 3)"}})
    text = " ".join(c.get("text", "") for c in r["result"]["content"])
    print("eval:", text[:160].replace("\n", " | "))
    sys.exit(0 if {"eval", "inspect", "tx", "export"} <= set(tools) and "WT=ok" in text else 1)
finally:
    p.kill()
