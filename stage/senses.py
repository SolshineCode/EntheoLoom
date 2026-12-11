"""The optional senses in one place: voice (stage.voice), lyrics (stage.lyrics) and the room (stage.roomsense).

`Senses` builds the three objects, applies the `senses` setting to them and gives the engine what it needs each
frame: `signals()` (the room's driver signals; the voice features travel with the Analyzer's), `packet_room()`,
`packet_lyrics()` and `voice_status()`. Nothing here opens a device: the Analyzer pushes audio into the voice
detector, and a camera source that is already running hands its frames to the room sensing.

The setting (settings.json `senses`, the `settings` command's `senses` field):
    voice   true   listen for a voice in the music (needs onnxruntime and silero-vad, else it is simply off)
    lyrics  false  experimental: turn sung phrases into text on this computer (needs faster-whisper)
    room    true   read movement from a camera source while one plays
    pose    false  experimental: raised hands from a pose model (needs mediapipe and a model file)
    share_lyrics  false  may the heard lyric lines be given to the Assistant's AI service and to MCP agents? Off: the
                         lines stay on this computer (the Setup sheet and the panel still show them). It switches no
                         part on or off here; stage.assistant.summarise reads it from the live packet's settings.

What leaves this computer: the sound and the camera pictures never do. The numbers (sound levels, "voice heard", the
room's movement and crowd) are part of the show summary that is sent to the AI service while the Assistant is used, and
that an MCP agent can read. The lyric lines are sent or shown to an agent only with `share_lyrics` on.
"""
import os

from . import lyrics as _lyrics
from . import roomsense as _room
from . import voice as _voice

DEFAULTS = dict(voice=True, lyrics=False, room=True, pose=False, share_lyrics=False)
KEYS = tuple(DEFAULTS)


def find_pose_model(state_dir=None):
    """Where the pose model file is looked for: `<state>/models/pose_landmarker.task` first, then the project's
    `models/camera/pose_landmarker_lite.task`. Returns the first that exists, else the first place (so the status
    line can say where to put it). Nothing is downloaded."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    places = ([os.path.join(str(state_dir), "models", "pose_landmarker.task")] if state_dir else []) + \
        [os.path.join(here, "models", "camera", "pose_landmarker_lite.task")]
    return next((p for p in places if os.path.isfile(p)), places[0])


def clean(v, base=None):
    """A full senses dict from a partial one (unknown keys and non-booleans raise ValueError). None: the defaults."""
    out = dict(DEFAULTS if base is None else base)
    if v is None:
        return out
    if not isinstance(v, dict):
        raise ValueError("senses must be an object with voice, lyrics, room, pose and share_lyrics set to true or false")
    for k, x in v.items():
        if k not in DEFAULTS:
            raise ValueError(f"senses: unknown field {str(k)[:32]!r}")
        if not isinstance(x, bool):
            raise ValueError(f"senses: {k} must be true or false")
        out[k] = x
    return out


class Senses:
    def __init__(self, config=None, state_dir=None, voice=None, lyrics=None, room=None):
        try:
            self.config = clean(config)
        except ValueError:
            self.config = dict(DEFAULTS)
        model = find_pose_model(state_dir)
        self.voice = voice if voice is not None else _voice.VoiceDetector()
        self.lyrics = lyrics if lyrics is not None else _lyrics.LyricsListener()
        self.room = room if room is not None else _room.RoomSense(pose_model=model)
        if self.lyrics.feed not in self.voice.listeners:
            self.voice.listeners.append(self.lyrics.feed)
        self.apply(self.config)

    def apply(self, config):
        """Switch the parts on and off to match a (clean) config. Lyrics need the voice gate, so they are off without it."""
        self.config = c = clean(config)
        self.voice.set_enabled(c["voice"])
        self.lyrics.set_enabled(c["lyrics"] and c["voice"])
        self.room.set_enabled(c["room"])
        self.room.set_pose(c["pose"] and c["room"])
        return dict(c)

    def signals(self):
        return self.room.signals()

    def set_tempo(self, bpm):
        self.room.set_tempo(bpm)

    def voice_status(self):
        return self.voice.status()

    def packet_room(self):
        return self.room.packet()

    def packet_lyrics(self):
        return self.lyrics.packet()

    def close(self):
        for part in (self.voice, self.lyrics, self.room):
            try:
                part.close()
            except Exception:   # noqa: BLE001
                pass
