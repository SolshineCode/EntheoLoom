"""The engine's side of saved looks and sound presets: commands, the worker's file work, the notice in the live packet.

`LooksMixin` is mixed into `stage.engine.Engine` (it keeps engine.py small), the way `TimelineMixin` is.

  look_save    {name, kind, from, tags?, as?}   capture the owner at path `from` (render thread) and write the file (worker)
  look_apply   {id, to, mode?, adjust?}         read the look (worker), then plan and apply it (render thread) as ONE
                                                `batch`: one undo step; with adjust "next" the edits go to NEXT
  preset_apply {id, to, mode?, adjust?}         the same for a sound preset (a starter preset needs no file)
  look_delete  {id}  /  look_rename {id, name}  file changes (worker)

Nothing here runs by itself: every one of these is a performer's (or the assistant's) explicit command. A look that
cannot be applied is an error in the live packet's `errors`; what happened (and what was skipped) goes in `looks.notice`.
"""
import itertools
import time

from . import looks as _lk

LOOK_CMDS = frozenset(["look_save", "look_apply", "look_delete", "look_rename", "preset_apply", "look_ready"])


def _text(c, key, what=None):
    v = c.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{what or key} must be text")
    return v


def _adjust(c):
    v = c.get("adjust")
    if v is None:
        return "live"
    if v not in ("live", "next"):
        raise ValueError("the adjust target must be 'live' or 'next'")
    return v


class LooksMixin:
    def _looks_init(self):
        self.looks = _lk.LookStore(self.state_dir)
        self._look_note = None
        self._look_seq = itertools.count(1)
        self._look_token = object()          # a worker-made `look_ready` carries this; a client's JSON cannot

    def _looks_live(self):
        """The `looks` key of the live packet: the last thing a look or preset did (or why it did not)."""
        return dict(notice=self._look_note)

    def _look_notice(self, what, lid, name, notes=(), level="info"):
        self._look_note = dict(seq=next(self._look_seq), what=what, id=lid, name=name, level=level,
                               notes=[str(n)[:200] for n in notes][:8], t=round(time.time(), 1))

    # ------------------------------------------------------------------ commands (render thread)
    def _cmd_look_save(self, cid, c, ts):
        kind, role = c.get("kind"), c.get("as", "look")
        if kind not in _lk.KINDS:
            raise ValueError("kind must be clip, layer or effect")
        if role not in _lk.ROLES:
            raise ValueError("as must be look or preset")
        tags = c.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError("tags must be a list of text")
        look = _lk.capture(self.comp, _text(c, "from"), _text(c, "name"), tags, role, kind)
        self._post_job(lambda: self._look_save_job(cid, look))

    def _look_save_job(self, cid, look):
        try:
            saved = self.looks.save(look)
        except Exception as ex:
            self._err(cid, "look_save", ex if isinstance(ex, ValueError) else f"{type(ex).__name__}: {ex}")
            return
        self._look_notice("saved", saved["id"], saved["name"], [f"Saved as {saved['name']}."])

    def _cmd_look_delete(self, cid, c, ts):
        lid = _text(c, "id")
        self._post_job(lambda: self._look_file_job(cid, "look_delete", lambda: self._deleted(lid)))

    def _deleted(self, lid):
        name = (self.looks.get(lid) or {}).get("name", lid)
        self.looks.delete(lid)
        self._look_notice("deleted", lid, name, [f"Deleted {name}."])

    def _cmd_look_rename(self, cid, c, ts):
        lid, name = _text(c, "id"), _text(c, "name")
        self._post_job(lambda: self._look_file_job(cid, "look_rename", lambda: self._renamed(lid, name)))

    def _renamed(self, lid, name):
        look = self.looks.rename(lid, name)
        self._look_notice("renamed", lid, look["name"], [f"Renamed to {look['name']}."])

    def _look_file_job(self, cid, label, fn):
        try:
            fn()
        except Exception as ex:
            self._err(cid, label, ex if isinstance(ex, ValueError) else f"{type(ex).__name__}: {ex}")

    def _cmd_look_apply(self, cid, c, ts):
        self._look_request(cid, c, "look_apply", "replace")

    def _cmd_preset_apply(self, cid, c, ts):
        self._look_request(cid, c, "preset_apply", "add")

    def _look_request(self, cid, c, label, default_mode):
        lid, to, adjust = _text(c, "id"), _text(c, "to"), _adjust(c)
        mode = c.get("mode", default_mode)
        if mode not in _lk.MODES:
            raise ValueError("mode must be replace or add")
        _lk.parse_owner(to)                                           # fail at once on a bad path
        builtin = _lk.builtin_look(lid) if isinstance(lid, str) else None
        if builtin is not None:                                       # a starter preset is code, not a file
            return self._look_run(label, builtin, to, mode, adjust)
        self._post_job(lambda: self._look_read_job(cid, label, lid, to, mode, adjust))

    def _look_read_job(self, cid, label, lid, to, mode, adjust):
        """Worker thread: read the file, then hand it to the render thread (the command is not counted twice)."""
        try:
            look = self.looks.load(lid)
        except Exception as ex:
            self._err(cid, label, ex if isinstance(ex, ValueError) else f"{type(ex).__name__}: {ex}")
            return
        ready = dict(cmd="look_ready", _as=label, _token=self._look_token, look=look, to=to, mode=mode, adjust=adjust)
        with self._lock:
            if self._closed:
                return
            self._own_ids.add(cid)                                    # the operator was counted when the request arrived
            self._q.append((cid, ready, None))

    def _cmd_look_ready(self, cid, c, ts):
        if c.get("_token") is not self._look_token:
            raise ValueError("look_ready is internal")
        self._look_run(c["_as"], c["look"], c["to"], c["mode"], c["adjust"])

    # ------------------------------------------------------------------ apply (render thread)
    def _look_run(self, label, look, to, mode, adjust):
        if label == "preset_apply" and look["role"] != "preset":
            raise ValueError(f"{look['name']} is a look, not a sound preset (use look_apply)")
        cmds, notes = _lk.plan_look(look, self.comp, to, mode, adjust)
        if cmds:
            self.comp.apply(dict(cmd="batch", owner=_lk.parse_owner(to)["owner"], cmds=cmds, adjust=adjust))
            where = "NEXT" if adjust == "next" else "now"
            self._look_notice("applied", look["id"], look["name"], [f"{look['name']} applied to {to} ({where})."] + notes,
                              "warn" if any(n.startswith("Skipped") for n in notes) else "info")
        else:
            self._look_notice("nothing", look["id"], look["name"], notes or [f"{look['name']} changes nothing here."], "info")
