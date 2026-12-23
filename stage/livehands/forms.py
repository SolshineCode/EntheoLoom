"""The clean form of each mudra on the drawn hand: 17 numbers as stage.livehands.retarget.Fit.pose, found by retarget.closed. After a change of the drawn hand's skeleton:

    python -m stage.livehands.forms          writes the table below anew"""
import re
import sys
from pathlib import Path

import numpy as np

# <<<
FORMS = {
    "gyan": [0.299, 0.436, 0.335, 0.535, 0.597, 0.432, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.298, 0.411],
    "shuni": [0.31, 0.438, 0.332, 0.05, 0.05, 0.05, 0.539, 0.689, 0.465, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.289, 0.683],
    "prithvi": [0.323, 0.445, 0.334, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.482, 0.697, 0.477, 0.05, 0.05, 0.05, 0.237, 0.914],
    "buddhi": [0.339, 0.547, 0.392, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.497, 0.57, 0.434, 0.132, 1.0],
    "prana": [0.392, 0.586, 0.487, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.475, 0.81, 0.627, 0.544, 0.618, 0.379, 0.023, 0.841],
    "apana": [0.131, 0.76, 0.28, 0.05, 0.05, 0.05, 0.526, 0.805, 0.568, 0.496, 0.748, 0.58, 0.05, 0.05, 0.05, 0.015, 0.574],
}
# >>>


def form(name):
    return np.array(FORMS[name])


def main():
    from .gesture import MUDRAS
    from .retarget import closed
    rows = "".join(f"    {n!r}: {np.round(closed(t), 3).tolist()},\n".replace("'", '"') for n, t in MUDRAS.items())
    f = Path(__file__)
    f.write_text(re.sub(r"(?s)(\n# <<<\n).*?(# >>>\n)", lambda m: m[1] + "FORMS = {\n" + rows + "}\n" + m[2], f.read_text("utf-8"), count=1), "utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
