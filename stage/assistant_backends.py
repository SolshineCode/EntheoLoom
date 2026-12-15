"""Back ends for the Stage assistant: the local command-line AI tools, run as child processes. No GL, no network code.

Every back end has the same small shape:

    backend.name, backend.label          what the settings list shows
    backend.available() -> bool          is the tool installed (no call is made to it)
    backend.run(prompt_text, timeout_s, cancel_event) -> answer text

Rules every back end follows (they are what keeps the show safe, so tests pin them):
  * the tool is started as a child process with no console window, from a small dedicated working folder under the
    state folder, never the user's home folder (the tools index their working folder and hang on a big one);
  * the prompt travels in a file or on stdin, never on the command line (command lines are visible to every process
    and are limited in length);
  * no flag that grants the tool permissions is passed: the model only has to return text;
  * the process (and everything it started) is killed when the time limit passes or `cancel_event` is set.

Prior art (ideas only, nothing imported): tools/agy_neon_runner.py drives `agy --print` through a pseudo-console
because the CLI only prints to a real console. See AntigravityBackend for what was found about its flags.
"""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0         # CREATE_NO_WINDOW
MAX_OUT = 1_000_000                                               # bytes of tool output kept at most
POLL = 0.03

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["coach", "suggest", "do"]},
        "say": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
        "commands": {"type": "array", "items": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
        "highlight": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["mode", "say", "steps", "commands", "highlight"],
}

SYSTEM_PROMPT = ("You are the assistant inside a live visuals program. You never use tools. "
                 "You reply with one JSON object that follows the schema in the prompt, and nothing else.")


class BackendError(Exception):
    """The tool could not give an answer (not installed, not logged in, crashed, no output)."""


class Timeout(BackendError):
    pass


class Cancelled(BackendError):
    pass


# ------------------------------------------------------------------ processes

def pid_alive(pid):
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))                # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        finally:
            k.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid):
    """Kill a process and everything it started. Never raises."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(int(pid))], capture_output=True, timeout=15,
                           creationflags=NO_WINDOW)
        else:
            import signal
            os.killpg(int(pid), signal.SIGKILL)
    except Exception:
        pass


def run_process(argv, stdin_bytes, cwd, timeout_s, cancel, env=None, max_out=MAX_OUT):
    """Run a child process with `stdin_bytes` on its stdin. Returns (returncode, stdout bytes, stderr bytes).
    Raises Timeout or Cancelled (after killing the process tree) and BackendError when the program cannot start or
    prints more than `max_out` bytes."""
    kw = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(cwd), env=env)
    if sys.platform == "win32":
        kw["creationflags"] = NO_WINDOW
    else:
        kw["start_new_session"] = True
    try:
        proc = subprocess.Popen(list(argv), **kw)
    except (OSError, ValueError) as ex:
        raise BackendError(f"could not start {Path(str(argv[0])).name}: {ex}") from None
    bufs = {"out": bytearray(), "err": bytearray()}
    over = threading.Event()

    def feed():
        try:
            proc.stdin.write(stdin_bytes)
            proc.stdin.close()
        except (OSError, ValueError):
            pass

    def drain(pipe, key):
        try:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    return
                b = bufs[key]
                if len(b) < max_out:
                    b += chunk
                if len(b) >= max_out:
                    over.set()
                    return
        except (OSError, ValueError):
            return

    threads = [threading.Thread(target=feed, daemon=True), threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True)]
    for t in threads:
        t.start()
    end = time.monotonic() + float(timeout_s)
    try:
        while proc.poll() is None:
            if cancel.is_set():
                kill_tree(proc.pid)
                raise Cancelled("stopped")
            if over.is_set():
                kill_tree(proc.pid)
                raise BackendError("the tool printed far more than an answer should be")
            if time.monotonic() > end:
                kill_tree(proc.pid)
                raise Timeout(f"no answer after {timeout_s:g} seconds")
            cancel.wait(POLL)
        for t in threads[1:]:
            t.join(3.0)
        if over.is_set():
            raise BackendError("the tool printed far more than an answer should be")
        return proc.returncode, bytes(bufs["out"]), bytes(bufs["err"])
    finally:
        if proc.poll() is None:
            kill_tree(proc.pid)
            try:
                proc.kill()
            except OSError:
                pass
        for p in (proc.stdout, proc.stderr, proc.stdin):
            try:
                p.close()
            except Exception:
                pass


def _tail(b, n=300):
    return b.decode("utf-8", "replace").strip()[-n:]


# ------------------------------------------------------------------ back ends

class Backend:
    name, label = "", ""

    def available(self):
        return False

    def run(self, prompt_text, timeout_s, cancel_event):
        raise NotImplementedError


class FakeBackend(Backend):
    """For tests: canned answers (strings or functions of the prompt, used in turn, then round again), a delay, a failure."""
    name, label = "fake", "Fake (tests)"

    def __init__(self, answers=None, delay=0.0, fail=None, name=None):
        self.answers = list(answers) if answers else ['{"mode": "coach", "say": "ok", "steps": [], "commands": [], "highlight": []}']
        self.delay, self.fail = delay, fail
        self.calls, self.cancelled = 0, 0
        self.prompts, self.timeouts = [], []
        self._lock = threading.Lock()
        if name:
            self.name = name

    def available(self):
        return True

    def run(self, prompt_text, timeout_s, cancel_event):
        with self._lock:
            n = self.calls
            self.calls += 1
            self.prompts.append(prompt_text)
            self.timeouts.append(timeout_s)
        if self.delay:
            if cancel_event.wait(min(self.delay, timeout_s)):
                self.cancelled += 1
                raise Cancelled("stopped")
            if self.delay > timeout_s:
                raise Timeout(f"no answer after {timeout_s:g} seconds")
        if cancel_event.is_set():
            self.cancelled += 1
            raise Cancelled("stopped")
        if self.fail is not None:
            raise self.fail
        a = self.answers[n % len(self.answers)]
        return a(prompt_text) if callable(a) else a


def _workdir(state_dir, name):
    d = Path(state_dir) / "assistant" / "work" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class OllamaBackend(Backend):
    """A model on this computer, served by Ollama (stage.localmodel): nothing leaves the computer. It runs on the
    processor, on a few threads, below normal priority, and only when there is memory to spare. `compact`: the Assistant
    gives it the short context made from the live show (stage.assistant_context), not the full manual, which a small
    model cannot use, and the Assistant keeps everything it answers to NEXT (PREVIEW). `aside()` says why the model
    must not be asked now (the show is struggling: stage.localmodel.Governor). Stop and a timeout close the connection,
    which ends the work in Ollama. This back end never downloads a model: `entheoloom model` does."""
    name, label, compact = "local", "Local model (Ollama, on this computer)", True
    CHECK_EVERY = 15.0

    def __init__(self, model=None, url=None, post=None, tags=None, lower=None, plan=None, now=time.monotonic, aside=None):
        from . import localmodel as _lm
        self._lm = _lm
        self.model, self.url = model or _lm.DEFAULT_MODEL, (url or _lm.OLLAMA_URL).rstrip("/")
        parts = urllib.parse.urlsplit(self.url)
        if parts.scheme != "http" or parts.hostname not in _lm.LOOPBACK:
            raise ValueError("a local model must be served on this computer (http://127.0.0.1:11434)")
        self._post = post                               # None: a connection of its own, which Stop can close
        self._aside, self._lowered = aside or (lambda: ""), False
        self._background = tags is None                 # the real question goes to a server: never on the caller's thread
        self._tags = tags or (lambda: _lm.local_models(self.url, timeout=2.0))
        self._lower = lower or _lm.lower_runners
        self._plan = plan or (lambda: _lm.plan(os.cpu_count(), _lm.ram_free_gb(), _lm.on_battery()))
        self._now, self._ok, self._at = now, False, None

    def available(self):
        """Is the model there? Never waits: Ollama is asked on a thread of its own, at most every CHECK_EVERY seconds
        (the panel asks often), and until the first answer is in this says no."""
        t = self._now()
        if self._at is None or t - self._at >= self.CHECK_EVERY:
            self._at = t
            if self._background:
                threading.Thread(target=self._check, name="stage-assistant-local-check", daemon=True).start()
            else:
                self._check()
        return self._ok

    def _check(self):
        try:
            self._ok = self._lm.has_model(self._tags(), self.model)
        except Exception:
            self._ok = False

    def _why_not(self):
        try:
            return str(self._aside() or "")
        except Exception:
            return ""

    def run(self, prompt_text, timeout_s, cancel_event):
        if cancel_event.is_set():
            raise Cancelled("stopped")
        why = self._why_not()
        if why:
            raise BackendError(f"the local model is {why}. Ask again when the show runs smoothly")
        pl = self._plan()
        if not pl.allowed:
            raise BackendError(pl.reason)
        body = dict(model=self.model, prompt=prompt_text, stream=False, format="json", think=False, keep_alive="2m",
                    options=dict(num_gpu=pl.num_gpu, num_thread=pl.threads, temperature=0.0, num_ctx=4096, num_predict=400))
        box, conn = {}, None
        if self._post is None:                          # straight to this computer: no proxy, and a socket that can be closed
            parts = urllib.parse.urlsplit(self.url)
            conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=max(float(timeout_s), 1.0))

        def work():
            try:
                if conn is None:
                    box["reply"] = self._post(self.url + "/api/generate", body, max(float(timeout_s), 1.0))
                    return
                conn.request("POST", "/api/generate", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                data = r.read()
                if r.status != 200:
                    raise OSError(f"HTTP {r.status}")
                box["reply"] = json.loads(data)
            except Exception as ex:
                box["error"] = ex

        def hang_up():
            """Close the connection under the waiting thread: Ollama stops generating when its client is gone."""
            if conn is not None:
                try:
                    if conn.sock is not None:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass
        th = threading.Thread(target=work, name="stage-assistant-local", daemon=True)
        th.start()
        end = time.monotonic() + float(timeout_s)
        try:
            while th.is_alive():
                if cancel_event.wait(POLL):
                    hang_up()
                    raise Cancelled("stopped")
                if time.monotonic() > end:
                    hang_up()
                    raise Timeout(f"no answer after {timeout_s:g} seconds")
                why = self._why_not()
                if why:                                     # the show began to struggle while the model was working
                    hang_up()
                    raise BackendError(f"the local model is {why}. The request was ended to keep the show smooth")
        finally:
            if conn is not None and not th.is_alive():
                try:
                    conn.close()
                except Exception:
                    pass
        if not self._lowered or self._lm.loaded_now(box.get("reply")):      # once for each load of the model
            self._lowered = True
            try:
                self._lower()
            except Exception:
                pass
        if "error" in box:
            raise BackendError(f"the local model did not answer ({type(box['error']).__name__}). Is Ollama running, and the model "
                               f"there? {self._lm.SETUP_HINT}")
        text = box.get("reply", {}).get("response") if isinstance(box.get("reply"), dict) else None
        if not isinstance(text, str):
            raise BackendError("the local model gave no text")
        return text


class ClaudeCodeBackend(Backend):
    """`claude -p` with the prompt on stdin.

    Confirmed from `claude --help` (Claude Code 2.1.x): `--output-format json` gives one result object whose `result`
    is the text. Flags used: `--tools ""` (no tools at all), `--no-session-persistence`, `--disable-slash-commands`,
    `--strict-mcp-config` (no MCP servers), `--setting-sources project` (the empty working folder has none, so the
    user's CLAUDE.md, memory and skills are not loaded: a one word question cost about 96,000 input tokens without
    these flags and about 4,000 with them) and a short `--system-prompt`. No permission flag is passed."""
    name, label = "claude", "Claude Code"

    def __init__(self, state_dir, command=None, which=shutil.which, model=None):
        self.workdir = Path(state_dir) / "assistant" / "work" / "claude"
        self.model = model
        if command is not None:
            self.command = list(command)
        else:
            exe = which("claude")                      # on Windows this is a .cmd shim: run the resolved path
            self.command = [exe] if exe else []

    def available(self):
        return bool(self.command)

    def argv(self):
        a = list(self.command) + ["-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
                                  "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "project",
                                  "--system-prompt", SYSTEM_PROMPT]
        if self.model:
            a += ["--model", str(self.model)]
        return a

    def run(self, prompt_text, timeout_s, cancel_event):
        if not self.command:
            raise BackendError("Claude Code is not installed (the `claude` command was not found)")
        self.workdir.mkdir(parents=True, exist_ok=True)
        rc, out, err = run_process(self.argv(), prompt_text.encode("utf-8"), self.workdir, timeout_s, cancel_event)
        text = out.decode("utf-8", "replace").strip()
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict) and "result" in data:
            if data.get("is_error") or rc != 0:
                raise BackendError(f"Claude Code: {str(data.get('result'))[:300]}")
            return str(data["result"])
        if rc != 0:
            raise BackendError(f"Claude Code failed ({rc}): {_tail(err) or _tail(out) or 'no message'}")
        if not text:
            raise BackendError("Claude Code returned nothing")
        return text


_ANSI = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][0-9A-B]|\x1b[=>]")


def strip_ansi(s):
    return _ANSI.sub("", s).replace("\r", "")


def _json_objects(text, limit=20):
    """Yield the dicts that start at each '{' in the text (at most `limit` starts tried)."""
    dec, i, tries = json.JSONDecoder(), text.find("{"), 0
    while i >= 0 and tries < limit:
        tries += 1
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                yield obj
        except (ValueError, RecursionError):
            pass
        i = text.find("{", i + 1)


def _agy_result(clean):
    """Pull agy's result object out of its console text. Returns the answer text, raises BackendError for an error
    result, or returns None while the object is not complete yet."""
    for variant in (clean, clean.replace("\n", "")):           # a wrapped console may break the JSON across lines
        for obj in _json_objects(variant):
            if "status" in obj or "structured_output" in obj or "response" in obj:
                status = str(obj.get("status", "SUCCESS")).upper()
                if status != "SUCCESS":
                    raise BackendError(f"Antigravity: {str(obj.get('response') or status)[:300]}")
                so = obj.get("structured_output")
                if isinstance(so, dict):
                    return json.dumps(so)
                if isinstance(obj.get("response"), str) and obj["response"].strip():
                    return obj["response"]
                return None
            if "mode" in obj:                                   # the answer itself
                return json.dumps(obj)
    return None


class AntigravityBackend(Backend):
    """`agy --print` through a pseudo-console (pywinpty), as tools/agy_neon_runner.py does.

    What was found (agy on this machine, 2026-12-06, from `agy --help` and one trivial prompt per variant):
      * `--print` needs its prompt as an argument: `agy --print` with the prompt on stdin fails ("flag needs an
        argument"). So the prompt is written to a file in the working folder and the only text on the command line
        is a fixed sentence naming that file ("Read the file prompt-xxxx.txt in the current directory and do exactly
        what it says"). agy reads the file without any permission prompt in print mode.
      * `--dangerously-skip-permissions` is NOT needed (the old runner passes it): the file read works without it.
      * `--sandbox` ("terminal restrictions enabled") works with the file read, so it is passed.
      * `--json-schema <file>` works, but only together with `--output-format json`; the result is then one JSON
        object with `status`, `response` and `structured_output` (the answer object).
      * agy exits by itself in about 5 to 10 seconds; the JSON is complete when it parses, so the run ends then.
      * it must be started from a small folder, never the home folder."""
    name, label = "antigravity", "Antigravity (agy)"
    SCHEMA_FILE = "answer.schema.json"

    def __init__(self, state_dir, exe=None, spawn=None, find=None, has_pty=None, model=None):
        self.workdir = Path(state_dir) / "assistant" / "work" / "agy"
        self.model = model
        self._find = find or _find_agy
        self.exe = exe if exe is not None else self._find()
        self._spawn = spawn or _winpty_spawn
        self._has_pty = has_pty or _has_winpty

    def available(self):
        return bool(self.exe) and Path(str(self.exe)).is_file() and bool(self._has_pty())

    def argv(self, prompt_name):
        a = [str(self.exe), "--print",
             f"Read the file {prompt_name} in the current directory and do exactly what it says. Output only the answer.",
             "--output-format", "json", "--json-schema", self.SCHEMA_FILE, "--sandbox"]
        if self.model:
            a += ["--model", str(self.model)]
        return a

    def run(self, prompt_text, timeout_s, cancel_event):
        if not self.exe:
            raise BackendError("Antigravity is not installed (agy.exe was not found)")
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / self.SCHEMA_FILE).write_text(json.dumps(ANSWER_SCHEMA), "utf-8")
        pfile = self.workdir / f"prompt-{uuid.uuid4().hex[:12]}.txt"
        pfile.write_text(prompt_text, "utf-8")
        pty, reader, buf, stop = None, None, [], threading.Event()
        try:
            try:
                pty = self._spawn(self.argv(pfile.name), str(self.workdir), (50, 4000))
            except Exception as ex:
                raise BackendError(f"could not start agy: {ex}") from None

            def read():
                while not stop.is_set():
                    try:
                        data = pty.read(4096)
                    except Exception:
                        return
                    if data:
                        buf.append(data)
                    else:
                        time.sleep(0.02)

            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            end, result = time.monotonic() + float(timeout_s), None
            while True:
                if cancel_event.is_set():
                    raise Cancelled("stopped")
                if time.monotonic() > end:
                    raise Timeout(f"no answer after {timeout_s:g} seconds")
                result = _agy_result(strip_ansi("".join(buf)))
                if result is not None:
                    return result
                if not pty.isalive():
                    break
                cancel_event.wait(0.05)
            reader.join(2.0)                                     # take what was printed just before it exited
            clean = strip_ansi("".join(buf))
            result = _agy_result(clean)
            if result is not None:
                return result
            line = next((l.strip() for l in clean.splitlines() if re.match(r"\s*(error|flag|usage)", l, re.I)), "")
            raise BackendError(f"Antigravity gave no answer{': ' + line[:200] if line else ''}")
        finally:
            stop.set()
            if pty is not None:
                for fn in (lambda: pty.terminate(force=True), lambda: pty.close(force=True)):
                    try:
                        fn()
                    except Exception:
                        pass
            try:
                pfile.unlink()
            except OSError:
                pass


def _find_agy():
    exe = shutil.which("agy")
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA")
    if local:
        p = Path(local) / "agy" / "bin" / "agy.exe"
        if p.is_file():
            return str(p)
    return None


def _has_winpty():
    try:
        import winpty  # noqa: F401
        return True
    except Exception:
        return False


def _winpty_spawn(argv, cwd, dimensions):
    import winpty
    return winpty.PtyProcess.spawn(list(argv), cwd=cwd, dimensions=dimensions)
