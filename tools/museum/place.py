"""Where the working files lie: the folder in the variable MUSEUM_WORK, else ./museum_work. raw/ holds what came from the museum or from skull.py, rose.py and leaf.py; traced/ what trace.py made of it."""
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("MUSEUM_WORK", "museum_work"))
RAW, TRACED = WORK / "raw", WORK / "traced"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
