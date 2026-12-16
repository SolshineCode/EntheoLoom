"""Pure unit tests for stage/panel/phone_logic.js (executed via Node ES modules, no real browser needed)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "stage" / "panel"
NODE = shutil.which("node")


def _run_js(script):
    if not NODE:
        pytest.skip("node is not installed")
    p = subprocess.run([NODE, "--input-type=module", "-e", script], cwd=str(PANEL), capture_output=True, text=True, timeout=15)
    assert p.returncode == 0, f"node failed:\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}"
    return json.loads(p.stdout)


def test_detect_phone_mode_query_override_and_touch_screen_heuristics():
    res = _run_js("""
import { detectPhoneMode } from './phone_logic.js';
console.log(JSON.stringify({
  forcedOn: detectPhoneMode({ search: '?phone=1', width: 1920, coarsePointer: false, maxTouchPoints: 0 }),
  forcedOff: detectPhoneMode({ search: '?phone=0', width: 390, coarsePointer: true, maxTouchPoints: 5 }),
  smallCoarse: detectPhoneMode({ search: '', width: 390, coarsePointer: true, maxTouchPoints: 5 }),
  narrowTouch: detectPhoneMode({ search: '', width: 600, coarsePointer: false, maxTouchPoints: 2 }),
  smallDesktopNoTouch: detectPhoneMode({ search: '', width: 600, coarsePointer: false, maxTouchPoints: 0 }),
  largeTablet: detectPhoneMode({ search: '', width: 1024, coarsePointer: true, maxTouchPoints: 5 }),
  desktop: detectPhoneMode({ search: '', width: 1280, coarsePointer: false, maxTouchPoints: 0 }),
}));
""")
    assert res == {
        "forcedOn": True,
        "forcedOff": False,
        "smallCoarse": True,
        "narrowTouch": True,
        "smallDesktopNoTouch": False,
        "largeTablet": False,
        "desktop": False,
    }


def test_telemetry_rate_throttling_hidden_lower_and_backoff():
    res = _run_js("""
import { parseTelemetryRate, computePollDelay, isConnectionStale } from './phone_logic.js';
console.log(JSON.stringify({
  rateDefault: parseTelemetryRate('', 4),
  rateExplicit: parseTelemetryRate('?phone=1&rate=8', 4),
  rateClampLow: parseTelemetryRate('?rate=0', 4),
  rateClampHigh: parseTelemetryRate('?rate=99', 4),
  phoneVisible4Hz: computePollDelay({ phoneMode: true, rateHz: 4, hidden: false, fails: 0, denied: false }),
  phoneHidden4Hz: computePollDelay({ phoneMode: true, rateHz: 4, hidden: true, fails: 0, denied: false }),
  phoneBackoff1: computePollDelay({ phoneMode: true, rateHz: 4, hidden: false, fails: 1, denied: false }),
  phoneBackoff4: computePollDelay({ phoneMode: true, rateHz: 4, hidden: false, fails: 4, denied: false }),
  phoneDenied: computePollDelay({ phoneMode: true, rateHz: 4, hidden: false, fails: 1, denied: true }),
  desktopVisible: computePollDelay({ phoneMode: false, rateHz: 4, hidden: false, fails: 0, denied: false }),
  staleFresh: isConnectionStale({ ok: true, fails: 0, lastOkAt: 1000, now: 1200, intervalMs: 250 }),
  staleOld: isConnectionStale({ ok: true, fails: 0, lastOkAt: 1000, now: 5000, intervalMs: 250 }),
  staleDown: isConnectionStale({ ok: false, fails: 2, lastOkAt: 4900, now: 5000, intervalMs: 250 }),
}));
""")
    assert res["rateDefault"] == 4
    assert res["rateExplicit"] == 8
    assert res["rateClampLow"] == 1
    assert res["rateClampHigh"] == 15
    assert res["phoneVisible4Hz"] == 250
    assert res["phoneHidden4Hz"] >= 2000 and res["phoneHidden4Hz"] > res["phoneVisible4Hz"]
    assert res["phoneBackoff4"] > res["phoneBackoff1"]
    assert res["phoneDenied"] == 3000
    assert res["desktopVisible"] <= 70
    assert res["staleFresh"] is False
    assert res["staleOld"] is True
    assert res["staleDown"] is True


def test_safe_action_retry_classification():
    res = _run_js("""
import { isSafeToRetry } from './phone_logic.js';
console.log(JSON.stringify({
  setParam: isSafeToRetry({ cmd: 'set', path: 'comp/master', value: 0.5 }),
  blackoutOn: isSafeToRetry({ cmd: 'blackout', op: 'on' }),
  blackoutOff: isSafeToRetry({ cmd: 'blackout', op: 'off' }),
  blackoutToggle: isSafeToRetry({ cmd: 'blackout', op: 'toggle' }),
  freezeOn: isSafeToRetry({ cmd: 'freeze', op: 'on' }),
  freezeToggle: isSafeToRetry({ cmd: 'freeze', op: 'toggle' }),
  showpilot: isSafeToRetry({ cmd: 'showpilot', on: true, style: 'flow' }),
  settings: isSafeToRetry({ cmd: 'settings', launch_unit: 'bar' }),
  go: isSafeToRetry({ cmd: 'go' }),
  tap: isSafeToRetry({ cmd: 'tap' }),
  launchCell: isSafeToRetry({ cmd: 'launch_cell', deck: 0, layer: 0, column: 0 }),
  undo: isSafeToRetry({ cmd: 'undo' }),
  layerAdd: isSafeToRetry({ cmd: 'layer_add' }),
}));
""")
    assert res["setParam"] is True
    assert res["blackoutOn"] is True
    assert res["blackoutOff"] is True
    assert res["blackoutToggle"] is False
    assert res["freezeOn"] is True
    assert res["freezeToggle"] is False
    assert res["showpilot"] is True
    assert res["settings"] is True
    assert res["go"] is False
    assert res["tap"] is False
    assert res["launchCell"] is False
    assert res["undo"] is False
    assert res["layerAdd"] is False


def test_pad_point_to_axes_clamps_and_inverts_y():
    res = _run_js("""
import { padPointToAxes } from './phone_logic.js';
const rect = { left: 100, top: 200, width: 200, height: 200 };
console.log(JSON.stringify({
  center: padPointToAxes(200, 300, rect),
  topRight: padPointToAxes(300, 200, rect),
  bottomLeft: padPointToAxes(100, 400, rect),
  outside: padPointToAxes(999, -50, rect),
}));
""")
    assert res["center"] == {"x": 0, "y": 0}
    assert res["topRight"] == {"x": 1, "y": 1}
    assert res["bottomLeft"] == {"x": -1, "y": -1}
    assert res["outside"] == {"x": 1, "y": 1}


def test_format_lean_state_defensive_when_absent_or_partial():
    res = _run_js("""
import { formatLeanState } from './phone_logic.js';
console.log(JSON.stringify({
  absent: formatLeanState({ fps: 30 }),
  nullLean: formatLeanState({ lean: null }),
  emptyLive: formatLeanState(null),
  nestedLean: formatLeanState({ stage_state: { lean: { enabled: true, preset: 'venue11', target_fps: 30, resolution: [854, 480], vram_budget_mb: 256, memory_mb: 480, software_gl: true } } }),
  topLeanOff: formatLeanState({ lean: { enabled: false } }),
  topLeanWeird: formatLeanState({ lean: { active: true, tier: 'low', warnings: ['No GPU'] } }),
}));
""")
    assert res["absent"] is None
    assert res["nullLean"] is None
    assert res["emptyLive"] is None
    assert res["nestedLean"]["active"] is True
    assert res["nestedLean"]["preset"] == "venue11"
    assert "venue11" in res["nestedLean"]["summary"]
    assert "854x480" in res["nestedLean"]["summary"]
    assert "30 fps" in res["nestedLean"]["summary"]
    assert any("256" in d for d in res["nestedLean"]["details"])
    assert any("480" in d for d in res["nestedLean"]["details"])
    assert any("llvmpipe" in d.lower() or "software" in d.lower() for d in res["nestedLean"]["details"])
    assert res["topLeanOff"]["active"] is False
    assert res["topLeanWeird"]["active"] is True
    assert any("No GPU" in d for d in res["topLeanWeird"]["details"])


def test_find_active_model_cell_prefers_selected_then_playing_then_deck():
    res = _run_js("""
import { findActiveModelCell } from './phone_logic.js';
const comp = {
  deck: 0,
  decks: [{
    columns: 4,
    slots: {
      '0:0': { name: 'Loop A', clip: { id: 'abc123' } },
      '0:1': { name: 'City', clip: { id: 'model:city_street' } },
      '1:2': { name: 'Tunnel', clip: { id: 'model:tunnel_ribs' } },
    },
  }],
};
const live = { transport: { playing: { '1': { cell: [0, 2] } } } };
console.log(JSON.stringify({
  selectedModel: findActiveModelCell(comp, live, [0, 0, 1]),
  playingFallback: findActiveModelCell(comp, live, [0, 0, 0]),
  deckFallback: findActiveModelCell(comp, { transport: { playing: {} } }, null),
  none: findActiveModelCell({ deck: 0, decks: [{ columns: 2, slots: {} }] }, null, null),
}));
""")
    assert res["selectedModel"]["pathPrefix"] == "clip/0/0/1/gen"
    assert res["playingFallback"]["pathPrefix"] == "clip/0/1/2/gen"
    assert res["deckFallback"]["pathPrefix"] == "clip/0/0/1/gen"
    assert res["none"] is None


def test_query_parsing_tolerates_malformed_percent_encoding():
    res = _run_js("""
import { detectPhoneMode, parseTelemetryRate } from './phone_logic.js';
console.log(JSON.stringify({
  badRate: parseTelemetryRate('?rate=%zz', 4),
  badKeyWithPhone: detectPhoneMode({ search: '?%zz=1&phone=1', width: 1280 }),
  badPhoneVal: detectPhoneMode({ search: '?phone=%E0%A4%A', width: 1280 }),
}));
""")
    assert res == {"badRate": 4, "badKeyWithPhone": True, "badPhoneVal": False}
