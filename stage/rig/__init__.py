"""Measuring a room with a projector and a webcam, and trying out mappings on it unattended.

    room.py       what everything else talks to: a display, a camera and a clock, and `Stop`
    sim.py        a simulated room with known geometry behind that same interface
    devices.py    the real projector window and webcam
    light.py      patterns, and showing them with soft fades only
    capture.py    photographs: averaging, the camera's delay, throwing away what movement or changed light spoiled
    scan.py       which projector pixel lights each camera pixel: stripes, decoding, how sure it is
    fit.py        from a scan to an ordinary, editable curved surface (stage.mapping.warp)
    metrics.py    how good the result looks in a photo
    check.py      `rig check`: is the set-up ready
    session.py    a night's folder: experiments in order, nothing overwritten, the best so far
    night.py      `rig run`: working through the experiments safely until a fixed time

Nothing here is needed for mapping by hand, and Stage never imports it. It needs opencv-python, which is already the
optional package behind camera sources. No sound is ever recorded. Pictures stay in the session folder on this computer.
"""
