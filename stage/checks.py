"""The Checks card in Setup, and "Run all before a show": picture, flicker, speed, sound. Every one is ordinary arithmetic on this computer: no network, no AI model, no account, no key.

    {"cmd": "checks", "do": "run", "what": "picture" | "flicker" | "speed" | "sound" | "all", "file"?: a clip's id or a recording's name}
    {"cmd": "checks", "do": "record"}       record a minute, then look for holes in its sound
    {"cmd": "checks", "do": "stop"}

For persons only. One after the other on a thread of its own; the picture check is stage.picturecheck, with its own rules for the webcam. Nothing starts while a show is performing.
The live packet's `checks` has a state, one sentence and the time for each; the panel saves them as a text on request."""
import threading
import time
from pathlib import Path

ORDER = ("picture", "flicker", "speed", "sound")
TITLES = dict(picture="The picture on the wall", flicker="Flashing light", speed="Speed", sound="Sound of a recording")
MINUTE = 60.0
MOST = 60                      # clips of a show that are looked at in one go


def clean(c):
    if not isinstance(c, dict) or set(c) - {"cmd", "do", "what", "file", "g"}:
        raise ValueError("checks: only do, what and file")
    do = c.get("do")
    if do not in ("run", "record", "stop"):
        raise ValueError("checks: do is run, record or stop")
    out = dict(do=do)
    if do == "run":
        if c.get("what") not in (*ORDER, "all"):
            raise ValueError("checks: what is one of " + ", ".join((*ORDER, "all")))
        out["what"] = c["what"]
        if c.get("file") is not None:
            if not isinstance(c["file"], str) or not 0 < len(c["file"]) <= 200 or c["what"] not in ("flicker", "sound"):
                raise ValueError("checks: file is a clip's id or a recording's name, for flicker or sound")
            out["file"] = c["file"]
    return out


class Checks:
    """picture: stage.picturecheck.PictureCheck; clips(): {id: path} of the library, used(): ids in the show; recordings: folder; record(command): the recorder; recording(): is it running?"""
    def __init__(self, picture, state_dir, clips, used, recordings, record, recording, busy, now=time.monotonic, speed=None, flicker=None, sound=None):
        self.picture, self.state_dir, self.clips, self.used, self.recordings = picture, state_dir, clips, used, Path(recordings)
        self.record, self.recording, self.busy, self._now = record, recording, busy, now
        self._fns = dict(speed=speed, flicker=flicker, sound=sound)
        self.lock, self.stop, self.thread = threading.RLock(), threading.Event(), None
        self.results, self.queue, self.now_doing, self.words = {}, [], "", ""
        self._until, self._picture_from, self._file = None, None, None

    # ---------------------------------------------------------------- the render thread
    def command(self, c, person=True):
        v = clean(c)
        if not person:
            raise ValueError("checks are started by a person, in Setup")
        with self.lock:
            if v["do"] == "stop":
                self.queue, self._file = [], None
                self.stop.set()
                if self._picture_from is not None:
                    self.picture.stop()
                if self._until is not None:
                    self._until = None
                    self.record(dict(cmd="rec", op="stop"))
                return
            if self.running():
                raise ValueError("a check is running: stop it first, or wait")
            why = self.busy()
            if why:
                raise ValueError(f"not now: {why}")
            self.stop.clear()
            self.words = ""
            if v["do"] == "record":
                self.record(dict(cmd="rec", op="start", seconds=MINUTE))
                self._until, self.now_doing = self._now() + MINUTE + 1.0, "Recording a minute: let the music play"
                return
            self._file = v.get("file")
            self.queue = list(ORDER) if v["what"] == "all" else [v["what"]]

    def running(self):
        return bool(self.queue or self.thread or self._until is not None or self._picture_from is not None)

    def _done(self, what, state, words, **more):
        with self.lock:
            self.results[what] = dict(state=state, words=words, at=self._now(), **more)

    def tick(self):
        """Every frame: cheap."""
        with self.lock:
            if self._until is not None:
                if self._now() > self._until and not self.recording():
                    self._until, self.queue, self._file = None, ["sound"], None
                return
            if self._picture_from is not None:
                if self.picture.am.running:
                    return
                p, self._picture_from = self.picture, None
                self._done("picture", p.state() if p.lights else "stop", p.words)
            if self.thread is not None:
                if self.thread.is_alive():
                    return
                self.thread = None
            if not self.queue:
                self.now_doing = ""
                return
            what = self.queue.pop(0)
            self.now_doing = TITLES[what]
            if what == "picture":
                try:
                    self.picture.command(dict(cmd="check_picture", do="run"), "panel")
                    self._picture_from = self._now()
                except ValueError as ex:
                    self._done("picture", "none", f"Not checked: {ex}")
                return
            job = getattr(self, "_job_" + what)
            file, self._file = self._file, None
            self.thread = threading.Thread(target=self._guarded, args=(what, job, file), name="stage-checks", daemon=True)
            self.thread.start()

    # ---------------------------------------------------------------- the worker
    def _guarded(self, what, job, file):
        from .filecheck import Stopped
        try:
            job(file)
        except Stopped:
            self._done(what, "none", "Stopped before it was done.")
        except ValueError as ex:
            self._done(what, "none", f"Not checked: {ex}.")
        except Exception as ex:                                      # noqa: BLE001  a check never harms the show
            self._done(what, "none", f"Not checked: something went wrong ({type(ex).__name__}).")

    def _say(self, words):
        with self.lock:
            self.now_doing = words

    def _path(self, name):
        """A clip of the library or a recording by its bare name; never any other file."""
        clips = self.clips()
        if name in clips:
            return Path(clips[name])
        if Path(name).name == name and (self.recordings / name).is_file():
            return self.recordings / name
        raise ValueError("there is no such clip or recording")

    def _job_flicker(self, file):
        from . import filecheck as F
        fn = self._fns["flicker"] or F.flicker
        clips = self.clips()
        names = [file] if file else [i for i in dict.fromkeys(self.used()) if i in clips][:MOST]
        if not names:
            self._done("flicker", "none", "Not checked: there are no clips of the library in this show. Pictures that Stage makes by itself are not looked at here.")
            return
        bad, failed = [], 0
        for i, n in enumerate(names):
            self._say(f"{TITLES['flicker']}: {i + 1} of {len(names)}")
            try:
                r = fn(self._path(n), stopped=self.stop.is_set, loops=n in clips)
            except ValueError:
                failed += 1
                continue
            if r["state"] != "good":
                bad.append(r["words"])
            elif file:
                self._done("flicker", "good", r["words"])
                return
        if bad:
            self._done("flicker", "stop", bad[0] + (f" And {len(bad) - 1} more clips." if len(bad) > 1 else ""), more=bad[1:20])
        elif failed == len(names):
            self._done("flicker", "none", "Not checked: the clips could not be read.")
        else:
            self._done("flicker", "look" if failed else "good", f"{len(names) - failed} clips of this show keep to the usual limit of three large changes of light a second."
                       + (f" {failed} could not be read." if failed else "") + " Effects and layers on top are not measured, and it does not make them safe for everyone.")

    def _job_speed(self, _):
        from . import speedcheck as SP
        from .filecheck import Stopped

        def wait(s):
            if self.stop.wait(s):
                raise Stopped
        d = (self._fns["speed"] or SP.run)(self.state_dir, wait=wait, say=lambda t: self._say(f"{TITLES['speed']}: {t}"))
        self._done("speed", d["state"], d["words"], more=[p["words"] for p in d["parts"]])

    def _job_sound(self, file):
        from . import filecheck as F
        if not file:
            found = sorted((p for p in self.recordings.glob("*.mp4")), key=lambda p: p.stat().st_mtime) if self.recordings.is_dir() else []
            if not found:
                self._done("sound", "none", "Not checked: there is no recording yet. Press Record a minute.")
                return
            file = found[-1].name
        d = (self._fns["sound"] or F.sound)(self._path(file), stopped=self.stop.is_set)
        self._done("sound", d["state"], d["words"])

    # ---------------------------------------------------------------- what the panel reads
    def packet(self):
        with self.lock:
            now = self._now()
            return dict(running=self.running(), doing=self.now_doing if self.running() else "", items=[dict(name=n, title=TITLES[n], **({k: v for k, v in r.items() if k != "at"} | dict(ago=round(now - r["at"]))
                        if (r := self.results.get(n)) else dict(state="none", words="Not checked yet.", ago=None))) for n in ORDER])
