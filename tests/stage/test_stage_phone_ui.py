"""Tests for the mobile-first phone panel files (phone.css, phone.js, fly.js, index.html, main.js)
served through StageServer and verified statically without needing a real browser."""
import http.client
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "stage" / "panel"
NODE = shutil.which("node")
sys.path.insert(0, str(ROOT))

from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402
from stage.clock import Clock  # noqa: E402


class _DummyAnalyzer:
    def features(self):
        return {k: 0.0 for k in ("level", "low", "mid", "high", "flux", "silence", "stale",
                                  "kick", "snare", "hat", "onset", "kick_n", "snare_n", "hat_n", "onset_n")}


def test_phone_panel_files_exist_and_index_hooks_phone_mode():
    for name in ("phone.css", "phone.js", "phone_logic.js", "fly.js"):
        assert (PANEL / name).is_file(), f"missing {name}"
    html = (PANEL / "index.html").read_text("utf-8")
    assert '/static/phone.css' in html
    assert 'id="phone-root"' in html
    assert html.count("__STAGE_TOKEN__") == 1


def test_phone_js_imports_fly_and_logic_and_follows_security_rules():
    phone_js = (PANEL / "phone.js").read_text("utf-8")
    fly_js = (PANEL / "fly.js").read_text("utf-8")
    phone_css = (PANEL / "phone.css").read_text("utf-8")

    # Phone panel reuses fly.js and phone_logic.js
    assert "from './fly.js'" in phone_js
    assert "from './phone_logic.js'" in phone_js
    assert "formatLeanState" in phone_js

    # Pairing endpoints wired
    assert "/api/pairing/overlay" in phone_js
    assert "/api/pairing/rotate" in phone_js
    assert "setToken" in phone_js

    # Essentials present: blackout, master, transitions, showpilot/theme, telemetry rate, stale banner
    for token in ("BLACKOUT", "comp/master", "showpilot", "phone-stale", "phone-lean", "setTelemetryConfig"):
        assert token in phone_js, f"expected {token!r} in phone.js"

    # Mobile-first CSS rules: touch targets >= 48px, phone-mode hides desktop #app
    assert "body.phone-mode" in phone_css
    assert "min-height: 48px" in phone_css or "min-height: 52px" in phone_css or "min-height: 56px" in phone_css

    # Security: no innerHTML, no external URLs, no eval
    for name, txt in (("phone.js", phone_js), ("fly.js", fly_js), ("phone.css", phone_css)):
        assert "innerHTML" not in txt, name
        assert "eval(" not in txt, name
        assert not re.search(r"https?://", txt), name


def test_server_serves_real_phone_assets_and_preserves_phone_query(tmp_path):
    lib_root = tmp_path / "lib"
    (lib_root / "clips").mkdir(parents=True)
    lib = sl.Library(lib_root)
    eng = se.Engine(lib_root, tmp_path / "state", analyzer=_DummyAnalyzer(), clock=Clock(), library=lib)
    tok = "phone-ui-test-token-999"
    srv = ss.StageServer(eng, lib, PANEL, port=0, token=tok)
    srv.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        # 1. Scanning the QR link redirects to /?phone=1 with cookie set and token stripped
        conn.request("GET", f"/?phone=1&k={tok}", headers={"Host": f"127.0.0.1:{srv.port}"})
        r = conn.getresponse()
        r.read()
        assert r.status == 302
        assert r.getheader("Location") == "/?phone=1"
        cookie = r.getheader("Set-Cookie").split(";")[0]

        # 2. Loading /?phone=1 with cookie returns index.html with token and phone assets linked
        conn.request("GET", "/?phone=1", headers={"Host": f"127.0.0.1:{srv.port}", "Cookie": cookie})
        r = conn.getresponse()
        html = r.read().decode("utf-8")
        assert r.status == 200
        assert tok in html and "/static/phone.css" in html and 'id="phone-root"' in html

        # 3. Every new static asset serves 200 with expected content-type
        for rel, ctype in (
            ("/static/phone.css", "text/css"),
            ("/static/phone.js", "text/javascript"),
            ("/static/phone_logic.js", "text/javascript"),
            ("/static/fly.js", "text/javascript"),
        ):
            conn.request("GET", rel, headers={"Host": f"127.0.0.1:{srv.port}", "Cookie": cookie})
            r = conn.getresponse()
            body = r.read()
            assert r.status == 200, rel
            assert r.getheader("Content-Type").startswith(ctype), (rel, r.getheader("Content-Type"))
            assert len(body) > 50
        conn.close()
    finally:
        srv.stop()
        eng.close()
        lib.close()


def test_modified_and_new_js_modules_have_valid_es_syntax():
    if not NODE:
        pytest.skip("node is not installed")
    for name in ("phone_logic.js", "fly.js", "phone.js", "api.js", "state.js", "monitors.js", "thumbs.js", "main.js"):
        p = subprocess.run([NODE, "--check", str(PANEL / name)], capture_output=True, text=True, timeout=10)
        assert p.returncode == 0, f"JS syntax error in {name}:\n{p.stderr}"


def test_fly_touch_pad_supports_keyboard_controls_and_aria_values():
    if not NODE:
        pytest.skip("node is not installed")
    script = """
import { readFileSync } from 'node:fs';
// Verify fly.js exposes ARIA slider bounds/values and handles keyboard navigation on both axes
const src = readFileSync('./fly.js', 'utf8');
if (!src.includes('aria-valuemin') || !src.includes('aria-valuemax') || !src.includes('aria-valuenow') || !src.includes('aria-valuetext')) {
  throw new Error('missing ARIA value/bound attributes in fly.js');
}
if (!src.includes("'keydown'") && !src.includes('"keydown"')) {
  throw new Error('missing keydown handler in fly.js');
}

// Execute createTouchPad with a lightweight DOM stub
const listeners = new Map();
class FakeNode {}
globalThis.Node = FakeNode;
function makeEl(tag) {
  const attrs = new Map();
  const el = Object.assign(new FakeNode(), {
    tagName: tag, style: {}, dataset: {}, className: '', textContent: '', children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    append(...kids) { this.children.push(...kids); },
    appendChild(k) { this.children.push(k); return k; },
    addEventListener(ev, fn) {
      if (!listeners.has(this)) listeners.set(this, {});
      (listeners.get(this)[ev] ||= []).push(fn);
    },
    dispatch(ev, e) { for (const fn of (listeners.get(this)?.[ev] || [])) fn(e); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; },
  });
  return el;
}
globalThis.document = {
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ textContent: String(t) }),
  querySelector: () => null,
  hidden: false,
  addEventListener() {},
  body: makeEl('body'),
};
globalThis.window = { location: { search: '', href: 'http://127.0.0.1/' }, history: { replaceState() {} } };
globalThis.performance = { now: () => 1000 };

const { createTouchPad } = await import('./fly.js');
const { sender } = await import('./api.js');
const sent = [];
sender.sendCoalesced = (key, payload) => sent.push(payload);

const padObj = createTouchPad({
  title: 'Move', xLabel: 'lane left/right', yLabel: 'lane up/down',
  xKey: 'lane_x', yKey: 'lane_y', getPrefix: () => 'clip/0/0/0/gen',
});
const padEl = padObj.el.children[1];
if (padEl.getAttribute('aria-valuemin') !== '-1' || padEl.getAttribute('aria-valuemax') !== '1') {
  throw new Error('bad aria bounds: ' + padEl.getAttribute('aria-valuemin') + '..' + padEl.getAttribute('aria-valuemax'));
}
padEl.dispatch('keydown', { key: 'ArrowRight', shiftKey: false, preventDefault() {} });
padEl.dispatch('keydown', { key: 'ArrowUp', shiftKey: false, preventDefault() {} });
const vt = padEl.getAttribute('aria-valuetext') || '';
if (!vt.includes('0.10') || !vt.includes('lane up/down')) {
  throw new Error('unexpected aria-valuetext: ' + vt);
}
if (!sent.some(c => c.path === 'clip/0/0/0/gen/lane_x' && c.value > 0)) throw new Error('ArrowRight did not send lane_x');
if (!sent.some(c => c.path === 'clip/0/0/0/gen/lane_y' && c.value > 0)) throw new Error('ArrowUp did not send lane_y');
padEl.dispatch('keydown', { key: 'Home', shiftKey: false, preventDefault() {} });
if (padEl.getAttribute('aria-valuenow') !== '0.00' && padEl.getAttribute('aria-valuenow') !== '0') {
  throw new Error('Home did not reset aria-valuenow: ' + padEl.getAttribute('aria-valuenow'));
}
console.log('ok');
"""
    p = subprocess.run([NODE, "--input-type=module", "-e", script], cwd=str(PANEL), capture_output=True, text=True, timeout=15)
    assert p.returncode == 0, f"node failed:\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}"


def test_reentering_phone_view_refreshes_structure_from_current_state():
    if not NODE:
        pytest.skip("node is not installed")
    script = """
class FakeNode {}
globalThis.Node = FakeNode;
function makeEl(tag) {
  const attrs = new Map();
  const el = Object.assign(new FakeNode(), {
    tagName: tag, style: {}, dataset: {}, className: '', textContent: '', children: [], hidden: false,
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    append(...kids) { this.children.push(...kids); },
    appendChild(k) { this.children.push(k); return k; },
    replaceChildren(...kids) { this.children = [...kids]; },
    prepend(...kids) { this.children.unshift(...kids); },
    addEventListener() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
  });
  return el;
}
function collectText(node, out = []) {
  if (!node) return out;
  if (typeof node === 'string') { out.push(node); return out; }
  if (node.textContent) out.push(node.textContent);
  for (const ch of (node.children || [])) collectText(ch, out);
  return out;
}
globalThis.document = {
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => Object.assign(new FakeNode(), { textContent: String(t) }),
  querySelector: () => null,
  getElementById: () => null,
  hidden: false,
  addEventListener() {},
  body: makeEl('body'),
};
globalThis.window = {
  location: { search: '?phone=1', href: 'http://127.0.0.1/?phone=1' },
  innerWidth: 390,
  matchMedia: () => ({ matches: true }),
  history: { replaceState() {} },
  addEventListener() {},
};
Object.defineProperty(globalThis, 'navigator', { value: { maxTouchPoints: 5 }, configurable: true });
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.performance = { now: () => 1000 };

const { S, emit } = await import('./state.js');
const { initPhone, setPhoneMode } = await import('./phone.js');

S.comp = { deck: 0, decks: [{ name: 'Deck One', columns: 1, slots: { '0:0': { name: 'Old Clip', clip: { id: 'c1' } } } }], layers: [{ name: 'L1' }] };
const root = makeEl('div');
initPhone(root);
if (!collectText(root).some(t => t.includes('Old Clip'))) throw new Error('initial clip missing');

// Switch to Desktop, update structure while Phone is inactive
setPhoneMode(false);
S.comp = { deck: 0, decks: [{ name: 'Deck Two', columns: 1, slots: { '0:0': { name: 'Updated Clip', clip: { id: 'c2' } } } }], layers: [{ name: 'L1' }] };
emit('structure', S.comp);

// Re-enter Phone view: structure must repaint with Updated Clip
setPhoneMode(true);
const texts = collectText(root);
if (!texts.some(t => t.includes('Updated Clip'))) {
  throw new Error('Phone view stayed stale after re-entering; saw: ' + texts.join(' | '));
}
console.log('ok');
"""
    p = subprocess.run([NODE, "--input-type=module", "-e", script], cwd=str(PANEL), capture_output=True, text=True, timeout=15)
    assert p.returncode == 0, f"node failed:\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}"


def test_state_polling_serializes_ticks_on_retry_and_visibility_change():
    if not NODE:
        pytest.skip("node is not installed")
    script = """
let visListeners = [];
globalThis.document = {
  hidden: false,
  querySelector: () => null,
  addEventListener(ev, fn) { if (ev === 'visibilitychange') visListeners.push(fn); },
};
globalThis.window = { location: { search: '?phone=1', href: 'http://127.0.0.1/?phone=1' } };
globalThis.performance = { now: () => 1000 };

let activeTimers = new Map();
let nextTimerId = 1;
globalThis.setTimeout = (fn, ms) => { const id = nextTimerId++; activeTimers.set(id, { fn, ms }); return id; };
globalThis.clearTimeout = (id) => { activeTimers.delete(id); };

let liveDeferreds = [];
let liveInFlight = 0;
let maxLiveInFlight = 0;
globalThis.fetch = (url) => {
  const path = String(url);
  if (path.includes('/api/live')) {
    liveInFlight += 1;
    if (liveInFlight > maxLiveInFlight) maxLiveInFlight = liveInFlight;
    return new Promise((resolve) => {
      liveDeferreds.push(() => {
        liveInFlight -= 1;
        resolve({
          ok: true, status: 200,
          json: async () => ({ revision: 1, values: {}, transport: {} }),
          text: async () => '{}',
        });
      });
    });
  }
  const body = path.includes('/api/structure')
    ? { revision: 1, comp: { deck: 0, decks: [], layers: [] }, next: { layers: [], slots: [] }, meta: { shows: [] } }
    : { version: 1 };
  return Promise.resolve({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) });
};

const { startPolling, retryNow, setTelemetryConfig } = await import('./state.js');
setTelemetryConfig({ phoneMode: true, rateHz: 4 });
startPolling();

// While first /api/live is still in flight, call retryNow() and fire visibilitychange multiple times
retryNow();
retryNow();
for (const fn of visListeners) fn();

if (maxLiveInFlight !== 1) {
  throw new Error('concurrent /api/live ticks started: maxLiveInFlight=' + maxLiveInFlight);
}
if (liveDeferreds.length !== 1) {
  throw new Error('expected exactly 1 in-flight live request, got ' + liveDeferreds.length);
}

// Resolve the in-flight tick and flush microtasks
liveDeferreds.shift()();
await new Promise((r) => queueMicrotask(() => queueMicrotask(() => queueMicrotask(() => queueMicrotask(r)))));
await new Promise((r) => setImmediate(r));

if (activeTimers.size !== 1) {
  throw new Error('expected exactly 1 scheduled poll timer, got ' + activeTimers.size);
}
const [onlyTimer] = activeTimers.values();
if (onlyTimer.ms !== 0) {
  throw new Error('expected deferred restart timer with delay 0, got ' + onlyTimer.ms);
}
console.log('ok');
"""
    p = subprocess.run([NODE, "--input-type=module", "-e", script], cwd=str(PANEL), capture_output=True, text=True, timeout=15)
    assert p.returncode == 0, f"node failed:\nSTDOUT: {p.stdout}\nSTDERR: {p.stderr}"

