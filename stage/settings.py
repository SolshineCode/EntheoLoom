"""`<state_dir>/settings.json`: the few things Stage remembers between runs that are not part of a show.

    audio_input    {name, kind}               the chosen sound input (kind: loopback | input | none)
    fallback_clip  a library clip id | null   what is shown when a playing clip cannot be
    launch_unit    a unit of stage.clock.LAUNCH_UNITS   what a GO with no unit of its own (the output window's Space key,
                                              MIDI set to "follow panel") waits for; null reads as "bar"
    window         {x, y, w, h}               the output window's place and size (windowed mode)
    monitor        {index, name, w, h}        the display the output was full screen on
    outputs        [{name, display, mode, size}] | null   output windows (stage.mapping.multiout); null = one, as before
    program_size   [w, h] | null              the program picture's size when --program-size is not given
    senses         {voice, lyrics, room, pose}   which optional senses run (stage.senses; lyrics and pose are off
                                              unless switched on)
    osc            {in_enabled, in_host, in_port, out_enabled, out_host, out_port, out_rate}   (stage.osc)
    lights         the lighting output, its patch and input (stage.lights); null = off, nothing patched
    session_log    true | false | null        the session log (stage.obs); null = on. Only the human's switch sets it
    session_thumbs true | false | null        small pictures of the output in the session log; null = off
    spout_out      {enabled, name, picture}   the output as a Spout sender (stage.spout_out); off unless switched on
    link           {enabled, start_stop}      Ableton Link (stage.ableton_link); off unless switched on
    lean_map       {size, ladder} | null       Lean Mode with mapping (stage.lean.mapping_out); null = automatic
    output_check   true | false | null        the background frozen / black output warning (stage.quality); null = on
    local_model    an Ollama model name | null   the local model that is asked when none is named (`entheoloom model --use
                                              NAME`): the co-pilot, the Assistant, the demo pilot; null = the default

Reading is tolerant: a missing file gives the defaults, an unreadable or odd file gives the defaults and is kept
beside the original as `settings.json.bad` (so a bad hand edit is never lost), and one bad value drops only that key.
Keys this version does not know are kept and written back. Writing is atomic (a temporary file, fsync, replace) and
can be handed to a worker (`schedule`), so the render thread never waits for the disk. A failed write is logged once
and never raises.
"""
import copy
import json
import os
import re
import shutil
import threading

_CLIP_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
KINDS = ("loopback", "input", "none")
VERSION = 1


def _int(v, lo=-10 ** 6, hi=10 ** 6):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError("not a whole number in range")
    return v


def _clip(v):
    if v is None:
        return None
    if not isinstance(v, str) or not _CLIP_ID.match(v):
        raise ValueError("fallback_clip must be a library clip id (letters, digits, - and _) or null")
    return v


from .clock import LAUNCH_UNITS as UNITS      # noqa: E402  (one list of launch units for the whole program)


def _unit(v):
    if v is None:
        return None
    if not isinstance(v, str) or v not in UNITS:
        raise ValueError("launch_unit must be one of " + ", ".join(UNITS))
    return v


def _flag(v):
    if v is None:
        return None
    if not isinstance(v, bool):
        raise ValueError("flash_limit must be true or false")
    return v


def _tempo_match(v):
    if v is None:
        return None
    from .tempomatch import parse_mode
    return parse_mode(v)


def _reactivity(v):
    if v is None:
        return None
    from .reactivity import parse_level
    return parse_level(v)


def _audio(v):
    if v is None:
        return None
    if not isinstance(v, dict) or not isinstance(v.get("name"), str) or not 0 < len(v["name"]) <= 200 or v.get("kind") not in KINDS:
        raise ValueError("audio_input must be {name, kind} with kind loopback, input or none")
    return dict(name=v["name"], kind=v["kind"])


def _window(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("window must be {x, y, w, h}")
    return dict(x=_int(v.get("x")), y=_int(v.get("y")), w=_int(v.get("w"), 160, 7680), h=_int(v.get("h"), 90, 4320))


def _monitor(v):
    if v is None:
        return None
    if not isinstance(v, dict) or not isinstance(v.get("name"), str) or len(v["name"]) > 200:
        raise ValueError("monitor must be {index, name, w, h}")
    return dict(index=_int(v.get("index"), 0, 64), name=v["name"], w=_int(v.get("w"), 1, 20000), h=_int(v.get("h"), 1, 20000))


def _outputs(v):
    from .mapping.multiout import clean_outputs
    return clean_outputs(v)


def _program_size(v):
    from .mapping.multiout import clean_program_size
    return clean_program_size(v)


def _osc(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("osc must be an object")
    from .osc import clean_settings
    return clean_settings(v)


def _lights(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("lights must be an object")
    from .lights.patch import clean_setting
    return clean_setting(v)


def _senses(v):
    if v is None:
        return None
    from .senses import clean
    return clean(v)


def _lean(v):
    if v is None:
        return None
    from .lean.profile import clean_setting
    return clean_setting(v)


def _lean_map(v):
    from .lean.mapping_out import clean_setting
    return clean_setting(v)


def _livehands(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("livehands must be an object")
    try:
        from .livehands.desk import clean_kept
    except ImportError:                              # a program without Live hands keeps what it finds
        return v
    try:
        return clean_kept(v)
    except Exception:                                # noqa: BLE001  whatever is in the file: Stage starts, with the defaults
        return clean_kept(None)


def _picture_check(v):
    if v is None:
        return None
    from .picturecheck import clean_kept
    return clean_kept(v)


def _spout_out(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("spout_out must be an object")
    from .spout_out import clean_settings
    return clean_settings(v)


def _ableton_link(v):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("link must be an object")
    from .ableton_link import clean_settings
    return clean_settings(v)


_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]{0,199}\Z")


def _model(v):
    if v is None:
        return None
    if not isinstance(v, str) or not _MODEL.match(v) or "//" in v:
        raise ValueError("local_model must be an Ollama model name (letters, digits and . _ / : -) or null")
    return v


def _switch(name):
    def check(v):
        if v is None:
            return None
        if not isinstance(v, bool):
            raise ValueError(f"{name} must be true or false")
        return v
    return check


CLEAN = dict(session_log=_switch("session_log"), session_thumbs=_switch("session_thumbs"), output_check=_switch("output_check"), senses=_senses, audio_input=_audio, sidechain_input=_audio, fallback_clip=_clip, window=_window, monitor=_monitor, launch_unit=_unit, flash_limit=_flag, flash_limit_auto=_switch("flash_limit_auto"), tempo_match=_tempo_match, reactivity=_reactivity,
             outputs=_outputs, program_size=_program_size, osc=_osc, lean=_lean, lean_map=_lean_map, lights=_lights, spout_out=_spout_out, link=_ableton_link, livehands=_livehands, picture_check=_picture_check, local_model=_model)


class Settings:
    def __init__(self, path, schedule=None, log=print):
        """schedule: fn(job) that runs job() on another thread (the engine's file worker); None writes on the caller."""
        self.path = path
        self._schedule, self._log = schedule, log
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self.error = None
        self._logged = False
        self._data = {}
        self._extra = {}
        self._load()

    # ---- reading
    def _load(self):
        try:
            with open(self.path, "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            raw = None
        except OSError as ex:
            self._fail(f"settings.json could not be read ({type(ex).__name__}): using the defaults")
            raw = None
        data = {}
        if raw is not None:
            try:
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not an object")
            except (ValueError, UnicodeDecodeError, RecursionError) as ex:   # a deeply nested file must not stop the start
                data = {}
                self._fail(f"settings.json is damaged ({type(ex).__name__}): using the defaults, the old file is kept as settings.json.bad")
                try:
                    shutil.copyfile(self.path, str(self.path) + ".bad")
                except OSError:
                    pass
        for k, fn in CLEAN.items():
            try:
                self._data[k] = fn(data.get(k))
            except ValueError:
                self._data[k] = None
        self._extra = {k: v for k, v in data.items() if k not in CLEAN and k != "version"}

    def _fail(self, msg):
        self.error = msg
        if not self._logged:
            self._logged = True
            try:
                self._log(f"[stage] {msg}")
            except Exception:
                pass

    # ---- access (any thread)
    def get(self, key, default=None):
        with self._lock:
            v = self._data.get(key)
        return default if v is None else copy.deepcopy(v)

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._data)

    def update(self, **kw):
        """Set values (validated: ValueError, and nothing changes, for a bad one) and save them."""
        clean = {}
        for k, v in kw.items():
            fn = CLEAN.get(k)
            if fn is None:
                raise ValueError(f"unknown setting {k!r}")
            clean[k] = fn(v)
        with self._lock:
            changed = any(self._data.get(k) != v for k, v in clean.items())
            self._data.update(clean)
        if changed:
            if self._schedule is not None:
                self._schedule(self._write)
            else:
                self._write()
        return changed

    def flush(self):
        """Write now, on this thread (shutdown, tests). True when the file is on disk."""
        return self._write()

    # ---- writing
    def _write(self):
        with self._wlock:
            with self._lock:
                out = dict(self._extra)
                out.update(copy.deepcopy(self._data))
                out["version"] = VERSION
            tmp = f"{self.path}.{os.getpid()}.tmp"
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                with open(tmp, "wb") as f:
                    f.write(json.dumps(out, indent=1).encode("utf-8"))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except Exception as ex:
                self._fail(f"settings.json could not be saved ({type(ex).__name__}: {ex})")
                try:
                    os.remove(tmp)
                except Exception:
                    pass
                return False
        return True
