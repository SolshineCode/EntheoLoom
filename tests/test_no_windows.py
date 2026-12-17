import os
import subprocess


def test_nothing_a_test_does_can_open_a_window(no_windows, tmp_path):
    if hasattr(os, "startfile"):
        os.startfile(str(tmp_path))
    subprocess.run(["explorer", str(tmp_path)])
    subprocess.run(["xdg-open", str(tmp_path)])
    assert len(no_windows) >= 2
