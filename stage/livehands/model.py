"""The one model file of Live hands. The installed program brings it along; a source checkout fetches it once with

    python -m stage.livehands.model          (it says what it will load and from where, and asks first; --yes does not ask)

It is Google's file, at a fixed address, and nothing but exactly that file is ever used: the size and the SHA-256 are checked when it is fetched and again when it is opened."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

NAME = "hand_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SIZE = 7819105
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
HERE = Path(__file__).resolve().parents[2] / "models" / "camera" / NAME
HINT = "Live hands needs its model file (7.8 MB, from Google, Apache-2.0). Fetch it once with: python -m stage.livehands.model"


def find(state_dir=None):
    """The model file, or None. First the state folder's `models`, then the program's own `models/camera`."""
    places = ([Path(state_dir) / "models" / NAME] if state_dir else []) + [HERE]
    return next((p for p in places if p.is_file()), None)


def read(path):
    """The file's bytes. ValueError when it is not exactly the file that is meant."""
    if os.path.getsize(path) != SIZE:
        raise ValueError(f"{NAME} is not the file Live hands knows (wrong size): delete it and fetch it again")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{NAME} is not the file Live hands knows (wrong checksum): delete it and fetch it again")
    return data


def fetch(dest=HERE, opener=None):
    """Loads it into `dest`. What does not match is thrown away: no half or foreign file is left behind."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    try:
        with (opener or urllib.request.urlopen)(URL, timeout=60) as r, open(part, "wb") as f:
            left = SIZE + 1
            while left > 0:
                piece = r.read(min(1 << 20, left))
                if not piece:
                    break
                f.write(piece)
                left -= len(piece)
        read(part)
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink()
    return dest


def main(argv=None, ask=input, say=print):
    args = sys.argv[1:] if argv is None else argv
    if set(args) - {"--yes"}:
        say(__doc__)
        return 2
    if HERE.is_file():
        try:
            read(HERE)
            say(f"The model file is already there: {HERE}")
            return 0
        except ValueError as ex:
            say(str(ex))
    say(f"This loads one file, {SIZE / 1e6:.1f} MB:\n  from {URL}\n  to   {HERE}\nIt is MediaPipe's hand landmarker by Google (Apache License 2.0). It runs on this computer; pictures stay here.")
    if "--yes" not in args:
        try:
            if ask("Load it? [y/N] ").strip().lower() not in ("y", "yes"):
                say("Nothing was loaded.")
                return 1
        except EOFError:
            say("Nothing was loaded (nobody answered; --yes does not ask).")
            return 1
    try:
        fetch(HERE)
    except (OSError, ValueError) as ex:
        say(f"That did not work: {ex}")
        return 1
    say("Done. Open the Hands tab in Stage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
