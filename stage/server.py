"""The Stage control server: a small HTTP server on the standard library that serves the browser panel and the API.

It queues commands into the engine, reads the engine's published snapshots and calls the library, and nothing more.
It binds to loopback by default and every request needs the token. The `X-Token` header is accepted everywhere; the
query `?k=` and the cookie the panel page sets are accepted only for `GET /`, `/static/*`, `/thumb/*` and
`/monitor/*` (things a browser fetches without scripting), never for `/api/*` or any POST. A request with an `Origin`
that is not this server, or a `Host` that is not an address this server answers on, is refused (cross-site requests,
DNS rebinding). Each connection has a socket timeout and the number of open connections is capped. It is not a
general web server: it serves only the panel folder, library thumbnails and the monitor frames an attached renderer
provides, and it holds no composition state of its own.
"""
import hmac
import collections
import json
import logging
import math
import os
import re
import secrets
import shutil
import socket
import socketserver
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from . import drivers as _dr
from .clock import LAUNCH_UNITS as _LAUNCH_UNITS
from . import effects as _fx
from . import library as _lib
from . import importer as _imp
from . import pairing as _pairing
from . import starter_job as _sj
from entheoloom import starter as _starter
from . import model as _md
from . import obs as _obs

log = logging.getLogger("stage.server")

IMPORT_MAX = 2 * 1024 ** 3             # bytes: the biggest video the import route takes
IMPORT_READ_TIMEOUT = 30.0             # seconds without progress before an upload is dropped (not a total)
UPLOAD_CHUNK = 1024 * 1024
SCENE_TAKE, SCENE_SEND = 1024 ** 3 + 1024 ** 2, 256 * 1024 ** 2      # bytes: the largest room scene taken in, and given to a browser
IMPORT_HEADROOM = 1024 ** 3            # free space wanted beyond three times the file
REQUEST_TIMEOUT = 10.0                 # seconds a connection may sit idle or stall mid-request
MAX_CONNECTIONS = 32
BODY_MAX = 256 * 1024
PHOTO_MAX = 120 * 1024 * 1024           # a photo of the wall for automatic mapping (stage.rig.photos.MAX_BYTES)
COMMANDS_MAX = 64
DRAIN_MAX = 4 * 1024 * 1024
THUMB_MAX = 8 * 1024 * 1024
LIMIT_MAX = 500
UNITS = list(_LAUNCH_UNITS)              # one list of launch units for the whole program (stage.clock)


def meta_extra():
    """The clip, layer and column launch options for `GET /api/meta` (DESIGN.md "Clip and layer launch options")."""
    return dict(play_modes=list(_md.PLAYS), transition_units=list(_md.TRANSITION_UNITS), triggers=list(_md.TRIGGERS),
                trigger_ops=["down", "up"], rate=[_md.RATE_MIN, _md.RATE_MAX])
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp",
                ".woff2": "font/woff2", ".json": "application/json; charset=utf-8"}
_CLIP_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_MONITOR = re.compile(r"(output|preview|figures)\.jpg\Z")
_JSON = "application/json; charset=utf-8"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
       "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
_NOT_BUILT = "<!doctype html><meta charset=utf-8><title>Stage</title><p>The Stage panel is not built yet.</p>"


class _Reply(Exception):
    """Raised inside a route to answer with a status and a JSON error."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def _bad(message):
    return _Reply(400, message)


def _q_int(q, key, default, lo, hi):
    v = q.get(key, [None])[0]
    if v is None or v == "":
        return default
    try:
        n = int(v)
    except ValueError:
        raise _bad(f"{key} must be a whole number") from None
    return min(max(n, lo), hi)


def _lan_addresses():
    """This machine's IPv4 addresses (best effort), for accepting the Host header when bound to all interfaces."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:          # no packet is sent by connect() on UDP
            s.connect(("192.0.2.1", 9))
            found.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in found if a and not a.startswith("127.") and a != "0.0.0.0")


class _HTTPD(ThreadingHTTPServer):
    """ThreadingHTTPServer with a cap on open connections and no silent sharing of a busy port on Windows."""
    daemon_threads = True
    allow_reuse_address = os.name != "nt"          # on Windows SO_REUSEADDR lets a second server bind a port in use
    request_queue_size = 64
    max_connections = MAX_CONNECTIONS
    reaper_every = 0.2

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)    # not HTTPServer's: its getfqdn() lookup can take seconds
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    def process_request(self, request, client_address):
        # the machine's own connections keep a reserved share of the slots: the operator's panel must always get in
        local = str(client_address[0]) in ("127.0.0.1", "::1")
        limit = self.max_connections if local else self.max_connections - max(1, self.max_connections // 4)
        with self._count_lock:
            full = self._open >= limit
            if not full:
                self._open += 1
        if full:
            try:
                request.settimeout(0.5)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release()

    def _release(self):
        with self._count_lock:
            self._open -= 1

    def __init__(self, server_address, handler, *a, **k):
        self._count_lock, self._open = threading.Lock(), 0
        self._watch_lock, self._watched, self._reaper_stop = threading.Lock(), {}, threading.Event()
        if ":" in str(server_address[0]):
            self.address_family = socket.AF_INET6
        super().__init__(server_address, handler, *a, **k)
        threading.Thread(target=self._reap, name="stage-reaper", daemon=True).start()

    def watch(self, sock, seconds):
        """Give this connection `seconds` in total for what follows (a whole request, not each read)."""
        with self._watch_lock:
            self._watched[sock] = time.monotonic() + seconds

    def unwatch(self, sock):
        with self._watch_lock:
            self._watched.pop(sock, None)

    def _reap(self):
        while not self._reaper_stop.wait(self.reaper_every):
            now = time.monotonic()
            with self._watch_lock:
                late = [s for s, t in self._watched.items() if t < now]
                for s in late:
                    del self._watched[s]
            for s in late:
                try:
                    s.shutdown(socket.SHUT_RDWR)            # unblocks the handler thread that is stuck reading
                except OSError:
                    pass

    def server_close(self):
        self._reaper_stop.set()
        super().server_close()


OBS_EVENTS_PER_MINUTE = 30           # refusal reports an agent's server may write into the session log
OBS_EVENT_COMMAND_BYTES = 2048       # ... and how much of the refused commands one report keeps
_obs_categories = ("invalid", "permission", "safety", "rate_limit", "other")


def agent_info(text):
    """What an MCP server said about itself in `X-Agent-Info` (JSON): {server, version, tool, stage, client: {name,
    version}}, every word cut short and nothing else kept. None when there is none or it is not that."""
    if not isinstance(text, str) or not text or len(text) > 2048:
        return None
    try:
        d = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(d, dict):
        return None

    def word(v):
        return v[:80] if isinstance(v, str) and v else None
    out = {k: word(d.get(k)) for k in ("server", "version", "tool", "stage") if word(d.get(k))}
    c = d.get("client")
    out["client"] = ({k: word(c.get(k)) for k in ("name", "version") if word(c.get(k))} or None) if isinstance(c, dict) else None
    return out


class StageServer:
    def __init__(self, engine, library, panel_dir, host="127.0.0.1", port=8770, token=None,
                 request_timeout=REQUEST_TIMEOUT, max_connections=MAX_CONNECTIONS, warn=print, importer=None,
                 on_imported=None, assistant=None, starter_url=None, pairing=None, on_token_rotated=None):
        self.starter_url = starter_url or _starter.DEFAULT_URL   # the starter pack's manifest (a local one in tests)
        self._starter = None
        self.welcome = None                               # a stage.welcome.Welcome, set by the app
        self.assistant = assistant                        # a stage.assistant.Assistant, or None (the routes then answer 404)
        self.engine, self.library, self.panel_dir = engine, library, Path(panel_dir)
        self.host, self.port = host, int(port)
        self.request_timeout, self.max_connections, self._warn = float(request_timeout), int(max_connections), warn
        self.importer, self.on_imported, self.import_timeout = importer, on_imported, IMPORT_READ_TIMEOUT
        self.pairing = pairing if pairing is not None else _pairing.PairingState()
        self.on_token_rotated = on_token_rotated
        self._rescan_again = False
        self._allowed, self._allowed_at, self.lan_refresh_every = None, 0.0, 10.0
        self._token_lock = threading.Lock()
        self.page_token = secrets.token_urlsafe(24)       # what the cookie holds: it opens pages and images, never the API
        self.token = token if token else secrets.token_urlsafe(24)
        self._httpd, self._thread = None, None
        self._lock = threading.Lock()
        self._obs_seen = collections.deque()                 # when the last refusal reports came (their rate limit)
        self._rescan = dict(running=False, result=None, error=None)
        self._logged_500 = False

    @staticmethod
    def _format_host(host):
        return f"[{host}]" if ":" in host and not host.startswith("[") else host

    @property
    def lan_host(self):
        """Best reachable LAN IPv4 address when bound to a non-loopback address, else None."""
        if self.host in ("0.0.0.0", ""):
            addrs = _lan_addresses()
            primary = _pairing._primary_route_address()
            return _pairing.pick_lan_address(addrs, primary=primary if primary in addrs else None)
        if self.host in ("127.0.0.1", "localhost", "::1"):
            return None
        return self.host

    @property
    def display_host(self):
        if self.host in ("0.0.0.0", ""):
            return self.lan_host or "127.0.0.1"
        return self.host

    @property
    def url(self):
        with self._token_lock:
            tok = self.token
        return f"http://{self._format_host(self.display_host)}:{self.port}/?k={tok}"

    @property
    def local_url(self):
        with self._token_lock:
            tok = self.token
        host = "[::1]" if self.host == "::1" else "127.0.0.1"
        return f"http://{host}:{self.port}/?k={tok}"

    @property
    def phone_url(self):
        with self._token_lock:
            tok = self.token
        return f"http://{self._format_host(self.display_host)}:{self.port}/?phone=1&k={tok}"

    def _rotate_token_snapshot(self, new_token=None):
        """Generate a fresh API token and page cookie secret, returning (token, page_token, version) atomically."""
        tok = new_token if new_token else secrets.token_urlsafe(24)
        ptok = secrets.token_urlsafe(24)
        with self._token_lock:
            self.token = tok
            self.page_token = ptok
            ver = self.pairing.bump_version()
        cb = self.on_token_rotated
        if cb is not None:
            try:
                cb(self)
            except Exception as ex:
                log.error("stage server: the token-rotation callback failed (%s)", type(ex).__name__)
        return tok, ptok, ver

    def rotate_token(self, new_token=None):
        """Generate a fresh API token and page cookie secret, invalidating all previous sessions."""
        tok, _, _ = self._rotate_token_snapshot(new_token)
        return tok

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self._httpd is not None:
            return
        outer = self

        class Handler(_Handler):
            server_ref = outer
            timeout = self.request_timeout

        if self.importer is None:
            state = getattr(self.engine, "state_dir", None)
            work = Path(state) / "imports" if state else Path(self.library.root).parent / "imports"
            self.importer = _imp.Importer(self.library.root, work)
        self.importer.on_done = self._import_finished
        httpd = _HTTPD((self.host, self.port), Handler)
        httpd.max_connections = self.max_connections
        self._httpd = httpd
        self.port = httpd.server_address[1]
        self._allowed = None
        if self.host != "127.0.0.1":
            self._warn(f"[stage] WARNING: the panel listens on {self.host}:{self.port}, so anyone on the network who has the "
                       "link can control the show.")
            self._warn("[stage] The link (with its token) travels unencrypted over plain http: share it only on a network "
                       "you trust.")
        self._thread = threading.Thread(target=httpd.serve_forever, name="stage-server", daemon=True,
                                        kwargs=dict(poll_interval=0.1))
        self._thread.start()

    def stop(self):
        httpd, self._httpd = self._httpd, None
        if httpd is None:
            return
        if self.importer is not None:
            self.importer.close()
        httpd.shutdown()
        httpd.server_close()
        if self._thread is not None:
            self._thread.join(3.0)

    # ------------------------------------------------------------------ auth
    def allowed_hosts(self):
        """Host names this server answers to: loopback names, plus this machine's addresses when it listens on all of
        them. Anything else in a Host header is a DNS-rebinding attempt."""
        if self._allowed is None:
            self._compute_allowed()
        return self._allowed

    def _compute_allowed(self):
        if self.host in ("0.0.0.0", ""):
            names = ["127.0.0.1", "localhost"] + _lan_addresses()
        elif self.host in ("127.0.0.1", "localhost"):
            names = ["127.0.0.1", "localhost"]
        elif self.host == "::1":
            names = ["::1", "localhost"]
        else:
            names = [self.host.lower()]
        self._allowed, self._allowed_at = tuple(names), time.monotonic()

    def _refresh_on_miss(self):
        """Bound to all interfaces, the machine's addresses change (another network): look again on a miss, but not
        more often than every `lan_refresh_every` seconds, so a stranger cannot make this a busy loop."""
        if self.host in ("0.0.0.0", "") and time.monotonic() - self._allowed_at >= self.lan_refresh_every:
            self._compute_allowed()
            return True
        return False

    @staticmethod
    def _split_host(text):
        """'Host:port' -> (host lowercased, port or None); (None, None) when it does not parse. IPv6 literals come in
        brackets and leave without them."""
        text = text.strip().lower()
        if not text or any(c in text for c in "/@ \t"):
            return None, None
        if text.startswith("["):
            end = text.find("]")
            if end < 0:
                return None, None
            host, rest = text[1:end], text[end + 1:]
            if not rest:
                return host, None
            if rest.startswith(":") and rest[1:].isdigit():
                return host, int(rest[1:])
            return None, None
        host, sep, port = text.rpartition(":")
        if not sep:
            return text, None
        if not port.isdigit() or not host or ":" in host:
            return None, None
        return host, int(port)

    def host_ok(self, host_header):
        if host_header is None:
            return True                                  # HTTP/1.0 clients; a browser (the rebinding case) always sends one
        host, port = self._split_host(host_header)
        if host is None or port not in (None, self.port):
            return False
        if host in self.allowed_hosts():
            return True
        return self._refresh_on_miss() and host in self._allowed

    def origin_ok(self, origin):
        """True when there is no Origin header, or it names this server (scheme http, an allowed host, our port)."""
        if origin is None:
            return True
        try:
            u = urlsplit(origin)
            host, port = (u.hostname or "").lower(), u.port
        except ValueError:
            return False
        if u.scheme != "http" or u.path not in ("", "/") or u.query or u.fragment or u.username or u.password:
            return False
        if (port if port is not None else 80) != self.port:
            return False
        if host in self.allowed_hosts():
            return True
        return self._refresh_on_miss() and host in self._allowed

    def authorised(self, handler, query, pages=False):
        """The token check. The `X-Token` header (the API token) is accepted everywhere. For `pages` (GET of /, /static,
        /thumb, /monitor) the link's `?k=` is accepted too, and the cookie, which holds a different secret
        (`page_token`) and so never opens the API."""
        with self._token_lock:
            api_tok, page_tok = self.token, self.page_token
        given = []
        h = handler.headers.get("X-Token")
        if h:
            given.append((h, api_tok))
        if pages:
            given += [(k, api_tok) for k in query.get("k", [])]
            cookie = handler.headers.get("Cookie")
            if cookie:
                try:
                    c = SimpleCookie(cookie)
                    if "stage_token" in c:
                        given.append((c["stage_token"].value, page_tok))
                except Exception:
                    pass
        ok = False
        for g, want in given:
            try:
                ok = hmac.compare_digest(g.encode("utf-8"), want.encode("utf-8")) or ok
            except Exception:
                pass
        return ok

    # ------------------------------------------------------------------ routes (return (status, content_type, bytes, extra headers))
    def r_isf(self, h, q, body):
        fn = getattr(self.engine, "list_isf", None)                # ISF shaders of the library (stage.isf)
        return self._json(fn() if callable(fn) else dict(folder="isf", shaders=[], issues=[]))

    def r_meta(self, h, q, body):
        kinds = {}
        for k in _dr.KINDS:
            try:
                kinds[k] = _dr.validate(_dr.default_spec(k))
            except Exception:
                kinds[k] = _dr.default_spec(k)
        meta = _fx.meta()
        meta.update(
            drivers=dict(kinds=kinds, modes=list(_dr.MODES), curves=list(_dr.CURVES), audio_sources=list(_dr.AUDIO_SOURCES),
                         trigger_sources=list(_dr.TRIGGER_SOURCES), lfo_shapes=list(_dr.LFO_SHAPES),
                         transition_sources=list(_dr.TRANSITION_SOURCES), transition_shapes=list(_dr.TRANSITION_SHAPES),
                         eq_presets=[dict(id=k, lo_hz=lo, hi_hz=hi) for k, lo, hi in _dr.EQ_PRESETS],
                         moves_with=list(_dr.MOVES_WITH), lfo_directions=list(_dr.LFO_DIRECTIONS),
                         macros=_dr.MACROS, max_per_control=4),
            transitions=list(_md.TRANSITIONS), units=list(UNITS), syncs=list(_md.SYNCS), directions=list(_md.DIRECTIONS),
            sides=list(_md.SIDES), action_on=list(_md.ACTION_ON), action_do=list(_md.ACTION_DO),
            colors=list(_lib.COLORS), orders=list(_lib.ORDERS),
            limits=dict(commands_per_post=COMMANDS_MAX, body_bytes=BODY_MAX, layers=_md.MAX_LAYERS, columns=_md.MAX_COLUMNS,
                        decks=_md.MAX_DECKS, effects=_md.MAX_EFFECTS, stars=_lib.MAX_STARS, library_page=LIMIT_MAX))
        meta.update(meta_extra())
        lp_fn = getattr(self.engine, "lean_packet", None)
        if callable(lp_fn):
            lpkt = lp_fn()
            meta["lean"] = lpkt
            if lpkt.get("active") and getattr(self.engine, "lean_gate", None) is not None:
                meta["lean_runnable"] = self.engine.lean_gate.catalog()["runnable"]
        return self._json(meta)

    def r_structure(self, h, q, body):
        rev, text = self.engine.structure()
        raw = q.get("rev", [None])[0]
        if raw is not None and raw != "":
            try:
                want = int(raw)
            except ValueError:
                raise _bad("rev must be a whole number") from None
            if want == rev:
                return self._json({"unchanged": True})
        fresh = getattr(self.engine, "want_fresh_structure", None)
        if fresh is not None:
            fresh()                                       # values changed since this text was built? rebuild for the next fetch
        return 200, _JSON, text.encode("utf-8"), {}

    def r_timeline(self, h, q, body):
        """The arrangement, with its own revision: {"unchanged": true} when `rev` is current, else {"revision", "arrangement"}."""
        rev, text = self.engine.timeline_structure()
        raw = q.get("rev", [None])[0]
        if raw is not None and raw != "":
            try:
                want = int(raw)
            except ValueError:
                raise _bad("rev must be a whole number") from None
            if want == rev:
                return self._json({"unchanged": True})
        return 200, _JSON, text.encode("utf-8"), {}

    def r_live(self, h, q, body):
        return self._json(self.engine.live())

    def r_cmd(self, h, q, body):
        try:
            cmds = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _bad("body is not valid JSON") from None
        if not isinstance(cmds, list):
            raise _bad("body must be a JSON array of commands")
        if len(cmds) > COMMANDS_MAX:
            raise _bad(f"at most {COMMANDS_MAX} commands per post")
        for c in cmds:
            if not isinstance(c, dict) or not isinstance(c.get("cmd"), str):
                raise _bad("every command must be an object with a text 'cmd'")
        source, who = self.sender(h)                     # an MCP server says so itself: an AI sent these, not a hand
        return self._json(dict(ok=True, ids=[self._submit(c, source, who) for c in cmds]))

    # ---- who is asking (for the session log, stage.obs). What a sender says about itself, never a guess
    @staticmethod
    def sender(h):
        """(source, who) for `engine.submit`: an `X-Agent` header is an AI agent (with what `X-Agent-Info` says of the MCP
        server, its client and the tool), the panel's pages say `X-Stage-Client: panel`, and anything else that holds the
        token is unknown (a script, another program)."""
        if h.headers.get("X-Agent"):
            return "agent", agent_info(h.headers.get("X-Agent-Info"))
        if h.headers.get("X-Stage-Client") == "panel":
            return "panel", None
        if h.headers.get("X-Stage-Client") == "demo-pilot":   # an automatic driver (play to the end), not an AI agent
            return "demopilot", dict(via="http")
        return None, dict(via="http")

    def _submit(self, c, source, who):
        try:
            return self.engine.submit(c, source=source, who=who)
        except TypeError:                                # an engine whose submit takes no `who` (or no `source`)
            if source == "agent":
                return self.engine.submit(c, source="agent")
            return self.engine.submit(c)

    # ---- the session log (stage.obs): the human's switch. These are routes, not commands, so nothing an assistant or
    # an agent may send reaches them, and a request that says it comes from an agent is refused here too
    def _obs_log(self):
        fn = getattr(self.engine, "obs_status", None)
        if not callable(fn) or getattr(self.engine, "obs", None) is None:
            raise _Reply(409, "the session log is not available in this run")
        return self.engine.obs

    @staticmethod
    def _humans_only(h):
        if h.headers.get("X-Agent"):
            raise _Reply(403, "the session log belongs to the human: an agent cannot switch it, open it or delete it")

    def r_obs(self, h, q, body):
        fn = getattr(self.engine, "obs_status", None)
        d = fn() if callable(fn) else dict(available=False, on=False)
        if h.headers.get("X-Agent"):                     # an agent may know that it is logged, not where the files are
            d = {k: v for k, v in d.items() if k not in ("folder", "file", "session")}
        return self._json(d)

    def r_obs_set(self, h, q, body):
        self._humans_only(h)
        d = self._object_body(body)
        if not d or any(k not in ("on", "thumbs") for k in d) or any(not isinstance(v, bool) for v in d.values()):
            raise _bad("expected {on: true | false} and / or {thumbs: true | false}")
        self._obs_log()
        try:
            return self._json(self.engine.set_session_log(on=d.get("on"), thumbs=d.get("thumbs"), who=_obs.actor(*self.sender(h))))
        except ValueError as ex:
            raise _bad(str(ex)[:200]) from None

    def r_obs_event(self, h, q, body):
        """An MCP server tells the log what it refused by itself (those commands never reach `/api/cmd`). Only that
        one kind of line, only from a sender that says it is an agent, every field cut to size."""
        if not h.headers.get("X-Agent"):
            raise _Reply(403, "only an agent's own server reports here")
        d = self._object_body(body)
        if d.get("kind") != "refused":
            raise _bad("kind must be refused")
        log = getattr(self.engine, "obs", None)
        if log is None:
            return self._json(dict(ok=False))
        now = time.monotonic()
        with self._lock:                                 # at most OBS_EVENTS_PER_MINUTE: an agent cannot fill the disk with refusals
            seen = self._obs_seen
            while seen and now - seen[0] > 60.0:
                seen.popleft()
            over = len(seen) >= OBS_EVENTS_PER_MINUTE
            if not over:
                seen.append(now)
        if over:
            log.emit("error", dict(kind="system"), where="obs", error=f"refusal reports over the limit of {OBS_EVENTS_PER_MINUTE} a minute were not written")
            raise _Reply(429, "too many reports: slow down")
        cat = d.get("category") if d.get("category") in _obs_categories else "other"
        cmds, used, cut = [], 0, False
        for c in (d.get("commands") if isinstance(d.get("commands"), list) else []):
            c = _obs.clean(c) if isinstance(c, dict) else None
            size = len(json.dumps(c)) if c is not None else 0
            if c is None or used + size > OBS_EVENT_COMMAND_BYTES or len(cmds) >= 16:
                cut = True
                continue
            cmds.append(c)
            used += size
        f = dict(by="mcp server", tool=str(d.get("tool") or "")[:60], reason=str(d.get("reason") or "")[:400], category=cat,
                 target=str(d.get("target") or "")[:12], commands=cmds)
        if cut:
            f["commands_cut"] = True
        log.emit("refused", _obs.actor(*self.sender(h)), **f)
        return self._json(dict(ok=True))

    def _obs_routes(self):
        return {"/api/obs": ("GET", self.r_obs), "/api/obs/event": ("POST", self.r_obs_event)}

    def r_library(self, h, q, body):
        text = q.get("text", [""])[0][:200]
        tags = [t.strip() for t in q.get("tags", [""])[0].split(",") if t.strip()][:20]
        beats = None
        raw = q.get("beats", [""])[0]
        if raw:
            try:
                beats = float(raw)
            except ValueError:
                raise _bad("beats must be a number") from None
            if not math.isfinite(beats):
                raise _bad("beats must be a number")
        source = q.get("source", [""])[0] or None
        order = q.get("order", ["recent"])[0] or "recent"
        if order not in _lib.ORDERS:
            raise _bad(f"order must be one of {', '.join(_lib.ORDERS)}")
        limit = _q_int(q, "limit", 200, 1, LIMIT_MAX)
        offset = _q_int(q, "offset", 0, 0, 10_000_000)
        kw = dict(text=text, tags=tags, beats=beats, source=source, order=order)
        try:
            page = self.library.search(limit=limit, offset=offset, **kw)
            if len(page) < limit and (page or offset == 0):
                total = offset + len(page)
            else:
                total = self.library.count(text=text, tags=tags, beats=beats, source=source)
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None
        clips = [r.as_dict() for r in page]
        if getattr(self.engine, "lean_active", False) and getattr(self.engine, "lean_gate", None) is not None:
            gate = self.engine.lean_gate
            for c in clips:
                c["lean"] = gate.classify_clip(c, clips).as_dict()
        return self._json(dict(clips=clips, total=total))

    def r_tags(self, h, q, body):
        return self._json(self.library.all_tags())

    def r_rescan(self, h, q, body):
        self.start_rescan()
        return self._json(dict(ok=True, running=True))

    def start_rescan(self):
        """Start a library scan on a worker thread, or ask the running one to go round once more."""
        with self._lock:
            if self._rescan["running"]:
                self._rescan_again = True
                return False
            self._rescan = dict(running=True, result=None, error=None)
        threading.Thread(target=self._do_rescan, name="stage-rescan", daemon=True).start()
        return True

    def _do_rescan(self):
        while True:
            try:
                res = self.library.rescan().as_dict()
                state = dict(running=False, result=res, error=None)
                refresh = getattr(self.engine, "refresh_paths", None)
                if refresh is not None:
                    refresh()
            except Exception as ex:
                state = dict(running=False, result=None, error=f"{type(ex).__name__}: {ex}"[:200])
            with self._lock:
                again, self._rescan_again = self._rescan_again, False
                self._rescan = dict(running=again, result=None, error=None) if again else state
            if not again:
                break
        cb = self.on_imported
        if cb is not None and state["error"] is None:
            try:
                cb()
            except Exception:
                log.exception("stage server: the import callback failed")

    # ---- importing videos
    def _import_finished(self, job):
        if job.get("state") == "done":
            self.start_rescan()

    def r_imports(self, h, q, body):
        return self._json(dict(jobs=self.importer.jobs()))

    def r_import_cancel(self, h, q, body):
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _bad("body is not valid JSON") from None
        jid = d.get("job") if isinstance(d, dict) else None
        if isinstance(jid, bool) or not isinstance(jid, int):
            raise _bad("expected an object with a whole-number job")
        state = self.importer.cancel(jid)
        if state is None:
            raise _Reply(404, "no such job")
        return self._json(dict(ok=True, state=state))

    def r_import(self, h, q, body):
        """Stream the request body to a temporary file and queue an import. Everything that can be refused is refused
        before the first body byte is read."""
        raw = h.headers.get("Content-Length")
        if raw is None:
            raise _Reply(411, "a Content-Length is required")
        if not raw.strip().isdigit():
            raise _bad("a valid Content-Length is required")
        size = int(raw)
        if size > IMPORT_MAX:
            raise _Reply(413, f"the file is larger than {IMPORT_MAX // 1024 ** 3} GB")
        if size == 0:
            raise _bad("the file is empty")
        try:
            filename = _imp.decode_filename(h.headers.get("X-Filename"))
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None
        ext = _imp.extension_of(filename)
        if ext is None:
            raise _Reply(415, "unsupported file type (allowed: " + " ".join(_imp.EXTENSIONS) + ")")

        def one(key):
            v = q.get(key, [None])[0]
            return v

        try:
            jid = self.importer.begin(filename, one("name"), one("tags") or "", one("beats"), one("bpm"), one("closure"),
                                      one("origin"), one("credit"), one("vision_events"), one("confirm_external"), one("keep_bpm"), one("neon"))
        except _imp.QueueFull as ex:
            raise _Reply(429, str(ex)) from None
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None
        path = self.importer.new_temp_path(ext)
        try:
            free = shutil.disk_usage(path.parent).free
        except OSError:
            free = 0
        if free < 3 * size + IMPORT_HEADROOM:
            self.importer.abort(jid, "not enough free disk space")
            raise _Reply(507, "not enough free disk space for this file")
        h.server.unwatch(h.connection)                    # a big upload takes a while: only a stall (no progress) ends it
        h.connection.settimeout(self.import_timeout)
        left = size
        try:
            with open(path, "wb") as f:
                while left > 0:
                    chunk = h.rfile.read(min(UPLOAD_CHUNK, left))
                    if not chunk:
                        raise ConnectionError("client closed during the upload")
                    f.write(chunk)
                    left -= len(chunk)
        except TimeoutError:
            self._drop_upload(jid, path, "the upload stalled and was dropped")
            raise
        except BaseException:
            self._drop_upload(jid, path, "the upload did not finish")
            raise
        h._unread = False
        self.importer.queue(jid, path)
        return self._json(dict(ok=True, job=jid))

    def _drop_upload(self, jid, path, why):
        try:
            Path(path).unlink()
        except OSError:
            pass
        self.importer.abort(jid, why)

    # ---- the starter pack ("Get starter loops")
    def _starter_job(self):
        with self._lock:
            if self._starter is None:
                self._starter = _sj.StarterJob(self.library.root, self.starter_url, after=self._rescan_and_wait)
            self._starter.url = self.starter_url
            return self._starter

    def _rescan_and_wait(self, timeout=600.0):
        """Rescan the library (as an import does) and return once that scan has finished."""
        self.start_rescan()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if not self._rescan["running"]:
                    return
            time.sleep(0.05)

    def r_starter(self, h, q, body):
        job = self._starter_job()
        if q.get("manifest", [""])[0] == "1":
            try:
                return self._json(job.check())
            except Exception as ex:
                return self._json(dict(error=getattr(ex, "why", str(ex))[:200], offline=bool(getattr(ex, "offline", False))), 502)
        return self._json(job.state())

    def r_starter_start(self, h, q, body):
        try:
            c = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, ValueError):
            raise _Reply(400, "not JSON") from None
        c = c if isinstance(c, dict) else {}
        groups, base = c.get("groups", []), c.get("base", True)
        if not isinstance(groups, list) or len(groups) > 16 or not all(isinstance(g, str) and len(g) <= 96 for g in groups) or not isinstance(base, bool):
            raise _Reply(400, "groups must be a list of names, base true or false")
        try:
            self._starter_job().start(groups, base)
        except _sj.Busy as ex:
            raise _Reply(409, str(ex)) from None
        return self._json(dict(ok=True))

    def r_starter_cancel(self, h, q, body):
        self._starter_job().cancel()
        return self._json(dict(ok=True))

    # ---- the first steps screen (stage.welcome): shown by itself only while `pending`
    def r_welcome(self, h, q, body):
        return self._json(dict(pending=self.welcome is not None and self.welcome.pending))

    def r_welcome_done(self, h, q, body):
        if self.welcome is not None:
            self.welcome.done()
        return self._json(dict(ok=True))

    # ---- vision events of clips already in the library (stage.visionjobs): the same runner the `vision` control command uses
    def _vision(self):
        fn = getattr(self.engine, "_vision_jobs", None)
        if callable(fn):
            return fn()
        with self._lock:
            if getattr(self, "_own_vision", None) is None:
                from .visionjobs import VisionJobs
                self._own_vision = VisionJobs(self.library.root)
            return self._own_vision

    def _vision_body(self, body):
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _bad("body is not valid JSON") from None
        if not isinstance(d, dict) or not isinstance(d.get("clip"), str) or not d["clip"]:
            raise _bad("expected an object with the clip's name")
        return d

    def r_vision(self, h, q, body):
        """GET: the analysis queue and, with ?clip=NAME, what is stored for that clip (`shown`, null when nothing)."""
        v = self._vision()
        shown = None
        clip = q.get("clip", [""])[0]
        if clip:
            try:
                shown = v.show(clip)
            except ValueError as ex:
                raise _Reply(404, str(ex)[:100]) from None
        return self._json(dict(jobs=v.jobs(), shown=shown))

    def r_vision_analyse(self, h, q, body):
        """POST {clip, backend: local | agy | both, confirm_external?}: queue an analysis (a re-analysis too). agy and both
        send the clip's frames to an external service: refused (403) unless confirm_external is true."""
        d = self._vision_body(body)
        from . import visionjobs as _vj
        try:
            jid = self._vision().submit(d["clip"], d.get("backend", "local"), confirm_external=d.get("confirm_external"),
                                        keep_bpm=d.get("keep_bpm"))
        except _vj._vz.ConsentError as ex:
            raise _Reply(403, str(ex)[:300]) from None
        except _vj.QueueFull as ex:
            raise _Reply(429, str(ex)) from None
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None
        return self._json(dict(ok=True, job=jid))

    def r_vision_beatmap(self, h, q, body):
        """GET ?clip=NAME[&bpm=N]: the stored beat map (key points on the tempo grid, a residual for each) and the clip's tempo;
        with bpm the same key frames re-snapped on that tempo as a preview (nothing stored). POST {clip, points?, confirm?, bpm?,
        offset?}: edit and store it (bpm sets the clip's beat count to the nearest whole count, a person's explicit choice)."""
        v = self._vision()
        try:
            if h.command == "GET":
                clip = q.get("clip", [""])[0]
                bpm = q.get("bpm", [""])[0]
                return self._json(dict(beatmap=v.beatmap(clip, float(bpm) if bpm else None), tempo=v.tempo(clip)))
            d = self._vision_body(body)
            bm = v.set_beatmap(d["clip"], points=d.get("points"), confirm=d.get("confirm"), bpm=d.get("bpm"), offset=d.get("offset"))
            return self._json(dict(ok=True, beatmap=bm, tempo=v.tempo(d["clip"])))
        except ValueError as ex:
            raise _bad(str(ex)[:160]) from None

    def r_vision_restore(self, h, q, body):
        d = self._vision_body(body)
        try:
            return self._json(dict(ok=True, restored=self._vision().restore_bpm(d["clip"])))
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None

    def r_vision_strip(self, h, q, body):
        try:
            data = self._vision().strip(q.get("clip", [""])[0])
        except (ValueError, OSError, RuntimeError) as ex:
            raise _Reply(404, str(ex)[:100]) from None
        return 200, "image/jpeg", data, {"Cache-Control": "private, max-age=600"}

    def r_vision_clear(self, h, q, body):
        d = self._vision_body(body)
        try:
            return self._json(dict(ok=True, cleared=self._vision().clear(d["clip"])))
        except ValueError as ex:
            raise _bad(str(ex)[:100]) from None

    def r_status(self, h, q, body):
        with self._lock:
            return self._json(dict(self._rescan))

    def r_user(self, h, q, body):
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise _bad("body is not valid JSON") from None
        if not isinstance(d, dict) or not isinstance(d.get("clip_id"), str):
            raise _bad("expected an object with a clip_id")
        lists = {}
        for k in ("add_tags", "remove_tags"):
            v = d.get(k, [])
            if not isinstance(v, list) or len(v) > 50 or not all(isinstance(t, str) for t in v):
                raise _bad(f"{k} must be a list of text")
            lists[k] = v
        try:
            rec = self.library.set_user(d["clip_id"], stars=d.get("stars"), add_tags=lists["add_tags"],
                                        remove_tags=lists["remove_tags"], color=d.get("color"))
        except KeyError:
            raise _Reply(404, "no such clip") from None
        except (ValueError, TypeError) as ex:
            raise _bad(str(ex)[:100]) from None
        return self._json(dict(clip=rec.as_dict()))

    # ---- files
    def index(self):
        try:
            text = (self.panel_dir / "index.html").read_text("utf-8")
        except (OSError, ValueError):
            return 200, "text/html; charset=utf-8", _NOT_BUILT.encode("utf-8"), {"Cache-Control": "no-store"}
        with self._token_lock:
            tok, ptok = self.token, self.page_token
        text = text.replace("__STAGE_TOKEN__", tok)
        return 200, "text/html; charset=utf-8", text.encode("utf-8"), {
            "Cache-Control": "no-store", "Set-Cookie": self._cookie_for(ptok)}

    @staticmethod
    def _cookie_for(page_token):
        return f"stage_token={page_token}; Path=/; HttpOnly; SameSite=Strict"

    def cookie_header(self):
        with self._token_lock:
            return self._cookie_for(self.page_token)

    def static(self, rel):
        rel = unquote(rel)
        if (not rel or "\\" in rel or "\x00" in rel or ":" in rel or rel.startswith("/")
                or any(p in ("", "..", ".") for p in rel.split("/"))):
            raise _Reply(404, "not found")
        ctype = STATIC_TYPES.get(Path(rel).suffix.lower())
        if ctype is None:
            raise _Reply(404, "not found")
        try:
            root = self.panel_dir.resolve()
            path = (root / rel).resolve()
            path.relative_to(root)
            if not path.is_file():
                raise _Reply(404, "not found")
            data = path.read_bytes()
        except (OSError, ValueError):
            raise _Reply(404, "not found") from None
        return 200, ctype, data, {"Cache-Control": "no-cache"}

    def thumb(self, clip_id):
        if not _CLIP_ID.match(clip_id):
            raise _Reply(404, "not found")
        rec = self.library.get(clip_id)
        if rec is None or rec.thumbnail is None:
            raise _Reply(404, "not found")
        try:
            root = Path(self.library.root).resolve()
            path = Path(rec.thumbnail).resolve()
            path.relative_to(root)
            if not path.is_file() or path.stat().st_size > THUMB_MAX:
                raise _Reply(404, "not found")
            data = path.read_bytes()
        except (OSError, ValueError):
            raise _Reply(404, "not found") from None
        return 200, "image/jpeg", data, {"Cache-Control": "private, max-age=3600"}

    def monitor(self, name):
        m = _MONITOR.match(name)
        if name == "figures.jpg" and getattr(self.engine, "figures", None) is not None:
            self.engine.figures.watch()                                # somebody looks: the working scene goes on playing
        fn = getattr(self.engine, "monitor_jpeg", None)
        if m is None or fn is None:
            raise _Reply(404, "not found")
        data = fn(m.group(1))
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise _Reply(404, "not found")
        return 200, "image/jpeg", bytes(data), {"Cache-Control": "no-store"}

    @staticmethod
    def _json(obj, status=200):
        return status, _JSON, json.dumps(obj, separators=(",", ":")).encode("utf-8"), {}

    # ---- assistant (stage.assistant): every route needs the X-Token header like the rest of /api
    def _assistant(self):
        if self.assistant is None:
            raise _Reply(404, "the assistant is not available")
        return self.assistant

    @staticmethod
    def _object_body(body):
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise _bad("body is not valid JSON") from None
        if not isinstance(d, dict):
            raise _bad("body must be a JSON object")
        return d

    @staticmethod
    def _refusal(ex):
        """A stage.assistant.Refused (or any ValueError from it) -> the answer: off or busy 409, unknown answer 404, else 400."""
        status = {"off": 409, "busy": 409, "missing": 404}.get(getattr(ex, "kind", "bad"), 400)
        return _Reply(status, str(ex)[:300])

    def r_assistant(self, h, q, body):
        return self._json(self._assistant().state())

    def r_assistant_ask(self, h, q, body):
        a, d = self._assistant(), self._object_body(body)
        try:
            i = a.ask(d.get("text"), mode=d.get("mode", "suggest"), target=d.get("target", "next"), repeat_bars=d.get("repeat_bars"))
        except ValueError as ex:
            raise self._refusal(ex) from None
        return self._json(dict(ok=True, id=i))

    def r_assistant_apply(self, h, q, body):
        a, d = self._assistant(), self._object_body(body)
        i = d.get("id")
        if isinstance(i, bool) or not isinstance(i, int):
            raise _bad("id must be a whole number")
        try:
            return self._json(dict(a.apply(i, indexes=d.get("indexes"))))
        except ValueError as ex:
            raise self._refusal(ex) from None

    def r_assistant_stop(self, h, q, body):
        return self._json(dict(ok=True, stopped=bool(self._assistant().stop())))

    def r_assistant_settings(self, h, q, body):
        a, d = self._assistant(), self._object_body(body)
        try:
            state = a.set_settings(**{k: d[k] for k in ("enabled", "backend", "timeout_s") if k in d})
        except ValueError as ex:
            raise self._refusal(ex) from None
        return self._json(dict(ok=True, state=state))

    def _assistant_routes(self):
        return {"/api/assistant": ("GET", self.r_assistant), "/api/assistant/ask": ("POST", self.r_assistant_ask),
                "/api/assistant/apply": ("POST", self.r_assistant_apply), "/api/assistant/stop": ("POST", self.r_assistant_stop),
                "/api/assistant/settings": ("POST", self.r_assistant_settings)}

    # ---- recordings (stage.recorder writes <state_dir>/recordings/; the REC button is the `rec` command)
    def r_recordings(self, h, q, body):
        from .recorder import list_recordings
        folder = Path(getattr(self.engine, "state_dir", ".")) / "recordings"
        return self._json(dict(recordings=list_recordings(folder, 20)))

    def _recording_routes(self):
        return {"/api/recordings": ("GET", self.r_recordings)}

    # ---- figures that play with the room (stage.play.desk): the working scene, the room's things, what there is to choose from
    def r_scenes(self, h, q, body):
        fn = getattr(self.engine, "scenes_api", None)
        if fn is None:
            raise _Reply(404, "room scenes are not available")
        rev, text = fn()
        if q.get("rev", [""])[0] == rev:
            return self._json({"unchanged": True})
        return 200, "application/json; charset=utf-8", text.encode("utf-8"), {"Cache-Control": "no-store"}

    def _scenes(self, h):
        desk = getattr(self.engine, "scenes", None)
        if desk is None:
            raise _Reply(404, "room scenes are not available")
        if h.headers.get("X-Agent") or h.headers.get("X-Stage-Client") != "panel":
            raise _Reply(403, "a room scene may be private: its pictures and files are for the person, in the panel")
        return desk

    def r_scenes_file(self, h, q, body):
        """?id=<scene>: the file that was made of it (`scene_pack` op export), which refuses while anything in it is private."""
        f = self._scenes(h).archive(q.get("id", [None])[0])
        if f is None:
            raise _Reply(404, "there is no file of this room scene: make one first")
        if f.stat().st_size > SCENE_SEND:
            raise _Reply(413, f"larger than {SCENE_SEND // 1024 ** 2} MB: take it from the folder scenes/out where Stage keeps its state")
        return 200, "application/octet-stream", f.read_bytes(), {"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{f.name}"'}

    def r_scenes_import(self, h, q, body):
        """The body: a room scene that somebody gave (stage.scenes.files). It goes into the list, private; nothing goes to the wall."""
        desk = self._scenes(h)
        raw = (h.headers.get("Content-Length") or "").strip()
        if not raw.isdigit():
            raise _Reply(411, "a Content-Length is required")
        size = int(raw)
        if size > SCENE_TAKE:
            raise _Reply(413, f"the file is larger than {SCENE_TAKE // 1024 ** 3} GB")
        folder = Path(desk.folder) / "in"
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < 2 * size + IMPORT_HEADROOM:
            raise _Reply(507, "not enough free disk space for this file")
        h.server.unwatch(h.connection)                    # a big upload takes a while: only a stall ends it
        h.connection.settimeout(self.import_timeout)
        path, left = folder / (secrets.token_hex(8) + ".tmp"), size
        try:
            with open(path, "wb") as f:
                while left > 0:
                    chunk = h.rfile.read(min(UPLOAD_CHUNK, left))
                    if not chunk:
                        raise ConnectionError("client closed during the upload")
                    f.write(chunk)
                    left -= len(chunk)
            h._unread = False
            name = desk.take(path)
        except ValueError as ex:
            raise _Reply(422, str(ex)[:300]) from None
        finally:
            path.unlink(missing_ok=True)
        self.start_rescan()
        return self._json(dict(ok=True, name=name))

    def r_scenes_picture(self, h, q, body):
        """?id=<scene>: the small picture it was saved with. Without: how the scene that is looked at would look in this room."""
        desk = self._scenes(h)
        i = q.get("id", [None])[0]
        data = desk.picture(i)
        if not data:
            raise _Reply(404, "not found")
        return 200, "image/jpeg", data, {"Cache-Control": "no-store"}

    def r_figures(self, h, q, body):
        fn = getattr(self.engine, "figures_api", None)
        if fn is None:
            raise _Reply(404, "figures are not available")
        rev, text = fn()
        if q.get("rev", [""])[0] == rev:
            return self._json({"unchanged": True})
        return 200, "application/json; charset=utf-8", text.encode("utf-8"), {"Cache-Control": "no-store"}

    # ---- MIDI mapping view (stage.midi): bindings, profiles and targets for the panel
    def r_midi(self, h, q, body):
        fn = getattr(self.engine, "midi_api", None)
        if fn is None:
            raise _Reply(404, "MIDI is not available")
        return self._json(fn())

    def _midi_routes(self):
        return {"/api/midi": ("GET", self.r_midi), "/api/figures": ("GET", self.r_figures), "/api/scenes": ("GET", self.r_scenes), "/api/scenes/picture.jpg": ("GET", self.r_scenes_picture), "/api/scenes/file": ("GET", self.r_scenes_file), "/api/scenes/import": ("POST", self.r_scenes_import), "/api/mapping": ("GET", self.r_mapping), "/api/automap": ("GET", self.r_automap), "/api/play": ("GET", self.r_play), "/api/check_picture.jpg": ("GET", self.r_check_picture),
                "/api/automap/photo.jpg": ("GET", self.r_automap_photo), "/api/automap/view": ("POST", self.r_automap_view),
                "/api/room/seen": ("GET", self.r_room_seen), "/api/room/seen/photo": ("POST", self.r_room_seen_photo),
                "/api/lights": ("GET", self.r_lights), "/api/lights/preview": ("GET", self.r_lights_preview)}

    def r_play(self, h, q, body):
        """What the Play along card offers (stage.playalong): the ready scenes, the MIDI instruments and sound inputs there are."""
        fn = getattr(self.engine, "play_api", None)
        if fn is None:
            raise _Reply(404, "Play along is not available")
        return self._json(fn())

    # ---- automatic mapping (stage.mapping.automap): where a wall scan stands, its proposals and its photo
    def r_automap(self, h, q, body):
        fn = getattr(self.engine, "automap_api", None)
        if fn is None:
            raise _Reply(404, "automatic mapping is not available")
        rev, text = fn()
        if q.get("rev", [""])[0] == str(rev):
            return self._json({"unchanged": True})
        return 200, "application/json; charset=utf-8", text.encode("utf-8"), {"Cache-Control": "no-store"}

    def r_automap_photo(self, h, q, body):
        box = getattr(self.engine, "automap", None)
        i = q.get("i", ["0"])[0]
        which = -1 if i == "room" else -2 if i == "unseen" else int(i) if i.isascii() and i.isdigit() and len(i) < 3 else 0      # room: the picture of several scans
        data = box.photo(which) if box is not None else None
        if not data:
            raise _Reply(404, "no scan yet")
        return 200, "image/jpeg", data, {"Cache-Control": "no-store"}

    def r_automap_view(self, h, q, body):
        """A photo of the still pattern from another place: the file itself as the body. It is opened in memory, only its pixels are
        kept, and what it shows is worked out in the background (stage.mapping.automap.AutoMap.add_photo)."""
        box = getattr(self.engine, "automap", None)
        if box is None:
            raise _Reply(404, "automatic mapping is not available")
        self._take_photo(h, box)
        return self._json(dict(ok=True))

    def _take_photo(self, h, box):
        """The body of an upload, kept in memory only, to `box.add_photo`."""
        raw = (h.headers.get("Content-Length") or "").strip()
        if not raw.isdigit():
            raise _Reply(411, "a Content-Length is required")
        size = int(raw)
        if size > PHOTO_MAX:
            raise _Reply(413, f"the photo is larger than {PHOTO_MAX // 1024 ** 2} MB")
        h.server.unwatch(h.connection)                    # a phone's upload over Wi-Fi takes a while: only a stall ends it
        h.connection.settimeout(self.import_timeout)
        parts, left = [], size
        while left > 0:
            chunk = h.rfile.read(min(UPLOAD_CHUNK, left))
            if not chunk:
                raise ConnectionError("client closed during the upload")
            parts.append(chunk)
            left -= len(chunk)
        h._unread = False
        try:
            box.add_photo(b"".join(parts))
        except ImportError:
            raise _Reply(503, "this needs the package opencv-python, which is not installed") from None
        except ValueError as ex:
            raise _Reply(422, str(ex)[:300]) from None

    def r_room_seen(self, h, q, body):
        """GET: where "Seen from: a phone photo" stands (stage.mapping.seen). POST: the photo itself."""
        box = getattr(getattr(self.engine, "mapping", None), "seen", None)
        if box is None:
            raise _Reply(404, "there is no projection mapping")
        return self._json(box.api())

    def r_room_seen_photo(self, h, q, body):
        self._take_photo(h, self.engine.mapping.seen)
        return self._json(dict(ok=True))

    # ---- Live hands (stage.livehands). The packet is in /api/live; these are the cameras to choose from, and the live view. The view, points and picture, is for a browser on this
    # computer only: not for a phone or another computer, and not for an AI agent
    def _hands(self, h):
        desk = getattr(self.engine, "livehands", None)
        if desk is None:
            raise _Reply(404, "Live hands is not available in this run")
        if h.headers.get("X-Agent") or h.headers.get("X-Stage-Client") != "panel":
            raise _Reply(403, "the hands' camera belongs to the person, in the panel: an agent reads the words in stage_hands")
        if str(h.client_address[0]) not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            raise _Reply(403, "the camera picture stays on the computer that runs Stage")
        return desk

    def r_hands_cameras(self, h, q, body):
        self._hands(h)
        from .livehands.camera import names
        return self._json(dict(cameras=[dict(number=i, name=n[:120]) for i, n in names()]))      # opens none

    def r_hands_view(self, h, q, body):
        status, ctype, data, _ = self._json(self._hands(h).view())
        return status, ctype, data, {"Cache-Control": "no-store"}

    def r_hands_picture(self, h, q, body):
        data = self._hands(h).picture()
        if not data:
            raise _Reply(404, "no picture")
        return 200, "image/jpeg", data, {"Cache-Control": "no-store"}

    # ---- Picture check (stage.picturecheck). Its words are in /api/live; these are its two pictures, for a browser on this computer only
    def r_check_picture(self, h, q, body):
        desk = getattr(self.engine, "picture", None)
        if desk is None:
            raise _Reply(404, "the picture check is not available in this run")
        if h.headers.get("X-Agent") or h.headers.get("X-Stage-Client") != "panel":
            raise _Reply(403, "pictures of the room are for the person, in the panel: an agent reads the words in stage_check")
        if str(h.client_address[0]) not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            raise _Reply(403, "the webcam's picture stays on the computer that runs Stage")
        data = desk.image("webcam" if q.get("what", ["map"])[0] == "webcam" else "map")
        if not data:
            raise _Reply(404, "no picture")
        return 200, "image/jpeg", data, {"Cache-Control": "no-store"}

    # ---- projection mapping (stage.mapping): the full surface set for the Mapping tab, with its own revision
    def r_mapping(self, h, q, body):
        fn = getattr(self.engine, "mapping_api", None)
        if fn is None:
            raise _Reply(404, "mapping is not available")
        rev, text = fn()
        raw = q.get("rev", [None])[0]
        if raw is not None and raw != "":
            try:
                want = int(raw)
            except ValueError:
                raise _bad("rev must be a whole number") from None
            if want == rev:
                return self._json({"unchanged": True})
        return 200, _JSON, text.encode("utf-8"), {}

    # ---- lights (stage.lights): the patch with its own revision, and what the fixtures show now
    def _lights_of(self):
        lt = getattr(self.engine, "lights", None)
        if lt is None:
            raise _Reply(404, "lights are not available")
        return lt

    def r_lights(self, h, q, body):
        from .lights import interfaces
        return self._json(dict(self._lights_of().api(), interfaces=interfaces()))

    def r_lights_preview(self, h, q, body):
        lt = self._lights_of()
        lt.watch()
        return self._json(lt.preview())

    # ---- sound input picker (stage.audio_input): the choice itself is the `audio_input` command
    def r_audio_devices(self, h, q, body):
        eng = self.engine
        devices = getattr(eng, "audio_devices", None)
        current = getattr(eng, "audio_input", None)
        sidechain = getattr(eng, "sidechain_input", None)
        return self._json(dict(devices=devices() if callable(devices) else [],
                               current=current() if callable(current) else dict(name="none", kind="none", ok=True, error=None),
                               sidechain=sidechain() if callable(sidechain) else dict(name="none", kind="none", ok=True, error=None)))

    # ---- live sources (stage.sources): Spout senders, and cameras only when asked (`?cameras=1`)
    def r_sources(self, h, q, body):
        """Computed on this HTTP thread, never the render thread: opening a camera to measure it takes seconds and lights
        its LED, so cameras are probed only with `?cameras=1`, at most once every 30 s (the engine passes the cache
        time to the package) and one probe at a time."""
        fn = getattr(self.engine, "list_sources", None)
        if not callable(fn):
            raise _Reply(404, "live sources are not available")
        return self._json(dict(sources=fn(cameras=q.get("cameras", [""])[0] == "1")))

    def r_loopsets(self, h, q, body):
        """Sets of loops that belong together (stage.loopsets), and the scenes that can be harvested into them (stage.bake.harvest)."""
        fn = getattr(self.engine, "list_loopsets", None)
        from .bake.harvest import SCENES
        return self._json(dict(sets=fn() if callable(fn) else [], scenes=[dict(id=k, title=s["title"], beats=s["beats"], tags=list(s["tags"])) for k, s in SCENES.items()]))

    def r_models(self, h, q, body):
        """The 3D model clips in the library's models folder (`.glb` files), for the Sources tab."""
        fn = getattr(self.engine, "list_models", None)
        models = fn() if callable(fn) else []
        if getattr(self.engine, "lean_active", False) and getattr(self.engine, "lean_gate", None) is not None:
            gate = self.engine.lean_gate
            models = [dict(m, lean=gate.classify_model(m).as_dict()) for m in models]
        return self._json(dict(models=models))

    def r_fonts(self, h, q, body):
        """The fonts a text cell can use (stage.glyphs), read from the system's font folders on this HTTP thread, once."""
        fn = getattr(self.engine, "list_fonts", None)
        return self._json(fn() if callable(fn) else dict(fonts=[], bundled=[], default=""))

    def r_lean(self, h, q, body):
        """Lean Mode profile, feature states (ON/DEGRADED/OFF), and capability gate catalog."""
        fn = getattr(self.engine, "lean_catalog", None)
        if not callable(fn):
            return self._json(dict(summary=dict(active=False, preset="off", tier="standard"), features={}, items={}, runnable={}))
        return self._json(fn())

    def r_model_points(self, h, q, body):
        """A model's points to pick from when calibrating a real object (`?model=model:box` or `box`): up to 4,000
        vertices with normals, the landmarks first (stage.meshes.model_points). Read on this HTTP thread, kept until
        the file changes. The name is checked by stage.meshes.model_name: no path gets through."""
        from . import meshes
        raw = q.get("model", [""])[0]
        mid = raw if meshes.model_name(raw) is not None else (meshes.PREFIX + raw)
        if meshes.model_name(mid) is None:
            raise _bad("model must be a 3D model's name: lower case letters, digits, - and _")
        fn = getattr(self.engine, "model_points", None)
        if not callable(fn):
            raise _Reply(404, "3D models are not available")
        try:
            data = fn(mid)
        except meshes.ModelError as ex:
            raise _Reply(422, f"that model cannot be read: {ex}") from None
        if data is None:
            raise _Reply(404, "no such model in the models folder")
        return self._json(data)

    # ---- a stripe scan as a helper for calibrating an object (stage.mapping.objscan; made by tools/room_scan.py)
    def _objscan(self):
        box = getattr(self.engine, "objscan", None)
        if box is None or box.info() is None:
            raise _Reply(404, "no scan: run tools/room_scan.py capture, then points, into the folder objscan of the state folder")
        return box

    def r_objscan(self, h, q, body):
        """{ok: true, size, photo, trusted, stamp}, or {ok: false} when there is no scan (not an error: most rooms
        have none)."""
        box = getattr(self.engine, "objscan", None)
        info = box.info() if box is not None else None
        return self._json(dict(info, ok=True) if info else dict(ok=False))

    def r_objscan_photo(self, h, q, body):
        data = self._objscan().photo()
        if not data:
            raise _Reply(404, "not found")
        return 200, "image/jpeg", data, {"Cache-Control": "no-store"}

    def r_objscan_lookup(self, h, q, body):
        """The projector pixel under a camera pixel of the scan's photo (`?x=&y=`): {ok: true, x, y, spread, n}, or
        {ok: false, error} when the scan has no honest answer there (an edge, a spot the projector does not reach):
        that is an answer, not a failure of the request."""
        box = self._objscan()
        try:
            x, y = float(q.get("x", [""])[0]), float(q.get("y", [""])[0])
        except ValueError:
            raise _bad("x and y must be numbers (camera pixels of the photo)") from None
        if x != x or y != y or abs(x) == float("inf") or abs(y) == float("inf"):
            raise _bad("x and y must be numbers (camera pixels of the photo)")
        try:
            return self._json(dict(box.lookup(x, y), ok=True))
        except ValueError as ex:
            return self._json(dict(ok=False, error=str(ex)[:200]))

    # ---- morph anchors (stage.anchor_desk): reading only; placing is the `anchors` command
    def _desk(self):
        desk = getattr(self.engine, "anchor_desk", None)
        if desk is None:
            raise _Reply(404, "anchors are not available")
        return desk

    def r_anchors(self, h, q, body):
        """Without `model`: {models: [{model, anchored, method?, confidence?, ...}], status} for every 3D model. With
        `?model=`: that model's anchors ({model, anchored, points?, provenance?, views, size})."""
        desk = self._desk()
        model = q.get("model", [None])[0]
        try:
            if model is None:
                return self._json(dict(models=desk.listing(), status=desk.status()))
            return self._json(desk.info(model))
        except ValueError as ex:
            raise _Reply(404, str(ex)[:200]) from None

    @staticmethod
    def _marks(text):
        marks = []
        for i, part in enumerate(p for p in (text or "").split(";") if p):
            try:
                xyz = [float(v) for v in part.split(",")]
            except ValueError:
                raise _bad("marks are x,y,z;x,y,z") from None
            if len(xyz) != 3 or len(marks) >= 3 or not all(-2.0 <= v <= 2.0 for v in xyz):
                raise _bad("marks are up to three x,y,z;x,y,z")
            marks.append((i + 1, xyz))
        return marks

    def r_anchor_view(self, h, q, body):
        """A PNG of a model from one side (`?model=&side=A..F`, A the front, E the top) with numbered `marks`
        (`x,y,z;x,y,z`), drawn without the GPU on this HTTP thread: the picture the Anchors sheet is clicked in."""
        desk = self._desk()
        marks = self._marks(q.get("marks", [""])[0])
        try:
            png = desk.view_png(q.get("model", [""])[0], q.get("side", ["A"])[0], marks)
        except ValueError as ex:
            raise _Reply(404 if "3D model" in str(ex) else 400, str(ex)[:200]) from None
        except Exception as ex:                          # a model that cannot be read
            raise _Reply(422, f"that model cannot be drawn: {str(ex)[:160]}") from None
        return 200, "image/png", png, {"Cache-Control": "no-store"}

    def r_anchor_pick(self, h, q, body):
        """The point of the model under pixel (`x`, `y`) of that picture: {ok: true, point: [x, y, z]} or {ok: false}."""
        desk = self._desk()
        try:
            x, y = float(q.get("x", [""])[0]), float(q.get("y", [""])[0])
        except ValueError:
            raise _bad("x and y are numbers (pixels of the picture)") from None
        try:
            hit = desk.pick(q.get("model", [""])[0], q.get("side", ["A"])[0], x, y)
        except ValueError as ex:
            raise _Reply(404 if "3D model" in str(ex) else 400, str(ex)[:200]) from None
        except Exception as ex:
            raise _Reply(422, f"that model cannot be read: {str(ex)[:160]}") from None
        if hit is None:
            return self._json(dict(ok=False, error="that place is not on the model"))
        return self._json(dict(ok=True, point=hit))

    def _source_routes(self):
        return {"/api/anchors": ("GET", self.r_anchors), "/api/anchor_view": ("GET", self.r_anchor_view),
                "/api/anchor_pick": ("GET", self.r_anchor_pick),
                "/api/sources": ("GET", self.r_sources), "/api/models": ("GET", self.r_models), "/api/loopsets": ("GET", self.r_loopsets), "/api/fonts": ("GET", self.r_fonts), "/api/isf": ("GET", self.r_isf),
                "/api/model_points": ("GET", self.r_model_points), "/api/objscan": ("GET", self.r_objscan),
                "/api/objscan/photo.jpg": ("GET", self.r_objscan_photo), "/api/objscan/lookup": ("GET", self.r_objscan_lookup)}

    def _audio_routes(self):
        return {"/api/audio/devices": ("GET", self.r_audio_devices)}

    # ---- saved looks and sound presets (stage.looks): the engine's LookStore; changes are commands (look_save, ...)
    def _look_store(self):
        store = getattr(self.engine, "looks", None)
        if store is None:
            raise _Reply(404, "saved looks are not available")
        return store

    def r_looks(self, h, q, body):
        store = self._look_store()
        return self._json(dict(looks=store.list_looks(), presets=store.list_presets()))

    def r_look(self, lid):
        from . import looks as _lk
        try:
            look = self._look_store().load(unquote(lid))
        except _lk.LookError as ex:
            raise _Reply(404, str(ex)[:200]) from None
        return self._json(_lk.look_json(look))

    def _look_routes(self):
        return {"/api/looks": ("GET", self.r_looks)}

    # ---- phone pairing: LAN info, projector QR overlay toggle, and token rotation (X-Token required)
    def r_pairing(self, h, q, body):
        return self._json(self.pairing.snapshot(self.host, self.port, lan_host=self.lan_host))

    def r_pairing_overlay(self, h, q, body):
        d = self._object_body(body)
        if d.get("toggle") is True:
            state = self.pairing.toggle_overlay()
        elif "on" in d:
            if not isinstance(d["on"], bool):
                raise _bad("on must be true or false")
            state = self.pairing.set_overlay(d["on"])
        else:
            raise _bad("expected {'on': true|false} or {'toggle': true}")
        return self._json(dict(ok=True, overlay=state))

    def r_pairing_rotate(self, h, q, body):
        if body:
            self._object_body(body)
        new_tok, page_tok, ver = self._rotate_token_snapshot()
        snap = self.pairing.snapshot(self.host, self.port, lan_host=self.lan_host)
        payload = json.dumps(dict(ok=True, token=new_tok, token_version=ver,
                                  display_url=snap["display_url"]), separators=(",", ":")).encode("utf-8")
        return 200, _JSON, payload, {"Set-Cookie": self._cookie_for(page_tok)}

    def _pairing_routes(self):
        return {"/api/pairing": ("GET", self.r_pairing),
                "/api/pairing/overlay": ("POST", self.r_pairing_overlay),
                "/api/pairing/rotate": ("POST", self.r_pairing_rotate)}

    def routes(self):
        return {**self._obs_routes(), **self._look_routes(), **self._assistant_routes(), **self._recording_routes(), **self._midi_routes(), **self._audio_routes(), **self._source_routes(), **self._pairing_routes(), "/api/livehands/cameras": ("GET", self.r_hands_cameras), "/api/livehands/view": ("GET", self.r_hands_view), "/api/livehands/picture": ("GET", self.r_hands_picture), "/api/meta": ("GET", self.r_meta), "/api/lean": ("GET", self.r_lean), "/api/structure": ("GET", self.r_structure),
                "/api/live": ("GET", self.r_live), "/api/timeline": ("GET", self.r_timeline), "/api/cmd": ("POST", self.r_cmd),
                "/api/library": ("GET", self.r_library), "/api/tags": ("GET", self.r_tags),
                "/api/library/rescan": ("POST", self.r_rescan), "/api/library/status": ("GET", self.r_status),
                "/api/library/user": ("POST", self.r_user), "/api/library/import": ("POST", self.r_import),
                "/api/library/vision": ("GET", self.r_vision), "/api/library/vision/analyse": ("POST", self.r_vision_analyse),
                "/api/library/vision/clear": ("POST", self.r_vision_clear),
                "/api/library/vision/beatmap": ("GET", self.r_vision_beatmap), "/api/library/vision/beatmap/edit": ("POST", self.r_vision_beatmap),
                "/api/library/vision/restore": ("POST", self.r_vision_restore), "/api/library/vision/strip": ("GET", self.r_vision_strip), "/api/library/imports": ("GET", self.r_imports), "/api/library/imports/cancel": ("POST", self.r_import_cancel),
                "/api/library/starter": ("GET", self.r_starter), "/api/library/starter/start": ("POST", self.r_starter_start),
                "/api/library/starter/cancel": ("POST", self.r_starter_cancel),
                "/api/welcome": ("GET", self.r_welcome), "/api/welcome/done": ("POST", self.r_welcome_done)}


class _Handler(BaseHTTPRequestHandler):
    server_ref = None
    timeout = REQUEST_TIMEOUT                 # StreamRequestHandler puts this on the socket: no connection waits forever
    server_version = "Stage"
    sys_version = ""

    def log_message(self, *a):
        pass

    def handle_one_request(self):
        """The timeout bounds the whole request (request line, headers, body, answer), not each read, so a client that
        sends a byte every few seconds cannot hold a connection slot."""
        self.server.watch(self.connection, self.timeout)
        try:
            super().handle_one_request()
        finally:
            self.server.unwatch(self.connection)

    def do_GET(self):
        self._serve("GET")

    def do_POST(self):
        self._serve("POST")

    def do_PUT(self):
        self._serve("PUT")

    def do_DELETE(self):
        self._serve("DELETE")

    def do_PATCH(self):
        self._serve("PATCH")

    def do_HEAD(self):
        self._serve("HEAD")

    def do_OPTIONS(self):
        self._serve("OPTIONS")

    def _send(self, status, ctype, data, extra=None, api=False, close=False):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", CSP)
        if api:
            self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, status, message, extra=None, close=False):
        self._send(status, _JSON, json.dumps({"error": message}).encode("utf-8"), extra, api=True, close=close)
        if close:
            self._finish_early_close()

    def _finish_early_close(self, limit=65536):
        """Half-close our write side after sending an early error response, then drain up to `limit` bytes of any
        unread request body until EOF or a brief timeout (RFC 7230 §6.6), so closing does not reset the connection on
        Windows before the client finishes writing or reads our answer."""
        try:
            self.wfile.flush()
        except OSError:
            pass
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        self._drain_available(limit=limit)

    def _drain(self, n):
        """Read and drop up to DRAIN_MAX bytes, so a client that is still sending sees our answer, not a reset."""
        left = min(n, DRAIN_MAX)
        while left > 0:
            chunk = self.rfile.read(min(65536, left))
            if not chunk:
                break
            left -= len(chunk)

    def _drain_available(self, limit=65536):
        """Throw away what the client has already sent (up to `limit`) without waiting for more, so closing does not
        reset the connection before the client has read our answer."""
        old = self.connection.gettimeout()
        self.connection.settimeout(0.1)
        try:
            while limit > 0:
                chunk = self.rfile.read1(min(65536, limit)) if hasattr(self.rfile, "read1") else self.rfile.read(1)
                if not chunk:
                    break
                limit -= len(chunk)
        except OSError:
            pass
        finally:
            try:
                self.connection.settimeout(old)
            except OSError:
                pass

    def _read_body(self):
        raw = self.headers.get("Content-Length")
        if raw is None or not raw.strip().isdigit():
            raise _Reply(411 if raw is None else 400, "a valid Content-Length is required")
        n = int(raw)
        if n > BODY_MAX:
            self._drain(n)
            raise _Reply(413, f"body is larger than {BODY_MAX} bytes")
        return self.rfile.read(n) if n else b""

    def _serve(self, method):
        srv = self.server_ref
        try:
            parts = urlsplit(self.path)
            query = parse_qs(parts.query, keep_blank_values=True)
            path = parts.path
            is_page = path == "/" or path.startswith(("/static/", "/thumb/", "/monitor/"))
            if not srv.host_ok(self.headers.get("Host")) or not srv.origin_ok(self.headers.get("Origin")):
                return self._error(403, "forbidden", close=True)
            if method == "HEAD":
                method = "GET"                           # answered like GET; _send leaves the body out for HEAD
            if not srv.authorised(self, query, pages=is_page and method == "GET"):
                return self._error(403, "forbidden", close=True)
            if is_page:
                if method != "GET":
                    return self._error(405, "method not allowed", {"Allow": "GET"}, close=True)
                if path == "/":
                    if query.get("k"):                   # the link's token: set the cookie and drop it from the address bar
                        kept = [(k, v) for k, vs in query.items() if k != "k" for v in vs]
                        loc = "/?" + urlencode(kept) if kept else "/"
                        return self._send(302, _JSON, b"", {"Location": loc, "Set-Cookie": srv.cookie_header(),
                                                            "Cache-Control": "no-store"})
                    res = srv.index()
                elif path.startswith("/static/"):
                    res = srv.static(path[len("/static/"):])
                elif path.startswith("/thumb/"):
                    res = srv.thumb(path[len("/thumb/"):])
                else:
                    res = srv.monitor(path[len("/monitor/"):])
                return self._send(res[0], res[1], res[2], res[3])
            route = srv.routes().get(path)
            if route is None and path.startswith("/api/looks/"):
                route = ("GET", lambda h, q, body, _id=path[len("/api/looks/"):]: srv.r_look(_id))
            if path == "/api/obs" and method == "POST":  # the one path with a GET (the status) and a POST (the switch)
                route = ("POST", srv.r_obs_set)
            if route is None:
                return self._error(404, "not found", close=method == "POST")          # its body is not read: a plain close would reset the connection
            if method != route[0]:
                return self._error(405, "method not allowed", {"Allow": route[0]}, close=method == "POST")
            streamed = path in ("/api/library/import", "/api/automap/view", "/api/room/seen/photo", "/api/scenes/import")
            self._unread = streamed                      # an upload's body is still on the wire when we refuse it
            body = self._read_body() if method == "POST" and not streamed else b""
            status, ctype, data, extra = route[1](self, query, body)
            self._send(status, ctype, data, extra, api=True)
        except _Reply as r:
            try:
                self._error(r.status, r.message, close=r.status in (411, 413) or getattr(self, "_unread", False))
            except OSError:
                pass
        except (BrokenPipeError, ConnectionError, TimeoutError, socket.timeout):
            self.close_connection = True                 # a client that stalled or left: just drop it
        except Exception:
            if not srv._logged_500:
                srv._logged_500 = True
                log.exception("stage server: request failed (further failures are not logged)")
            try:
                self._error(500, "internal error")
            except Exception:
                self.close_connection = True
