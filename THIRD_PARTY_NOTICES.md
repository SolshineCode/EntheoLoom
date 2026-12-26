# Third-party notices

## Bundled fonts

In `stage/textfonts/`, unmodified, from the Google Fonts repository. Both under the **SIL Open Font License 1.1**; the full
licence text is beside each file.

| Font | Files | Copyright |
|---|---|---|
| Montserrat (variable) | `Montserrat-wght.ttf`, `Montserrat-OFL.txt` | 2024 The Montserrat.Git Project Authors (https://github.com/JulietaUla/Montserrat.git) |
| Bebas Neue | `BebasNeue-Regular.ttf`, `BebasNeue-OFL.txt` | 2010 Dharma Type |

Text can also use the fonts installed on your computer; none of those are included or copied.

## Inside the Windows setup file

The setup file (`installer/windows`) redistributes the following, unmodified except for leaving out parts the program does
not use. The exact versions, addresses and checksums are in `installer/windows/pins.json` and `requirements.lock`; every
licence text is installed in the folder `licences` of the program. The source code repository contains none of it.

| Part | Licence | Source code |
|---|---|---|
| EntheoLoom itself | AGPL-3.0-or-later; the drum weights in `stage/models` CC BY-NC-SA 4.0 | installed as readable source, and https://github.com/SolshineCode/EntheoLoom at the commit named in `app/installed.json` |
| CPython 3.11 (python-build-standalone build), with OpenSSL 3, SQLite, libffi, zlib, bzip2, xz, expat | PSF-2.0 and the licences in its LICENSE.txt; OpenSSL Apache-2.0 | https://www.python.org/downloads/source/ and https://github.com/astral-sh/python-build-standalone (release 20261215) |
| FFmpeg 8.1.3 (`ffmpeg.exe`, `ffprobe.exe` and its libraries), built by this project with x264, libvpx, dav1d, snappy, zlib and NVIDIA's nv-codec-headers, and the runtimes of GCC and mingw-w64. A separate program that EntheoLoom starts | **GPL-2.0-or-later**, because of x264. libvpx BSD-3-Clause, dav1d BSD-2-Clause, snappy BSD-3-Clause, zlib Zlib, nv-codec-headers MIT, GCC runtime GPL-3.0 with the runtime exception, mingw-w64 runtime its own permissive terms | `EntheoLoom-Setup-sources.zip`, published with the setup file: every archive it was built from, and the build script (`installer/windows/ffmpeg/build.sh`) |
| opencv-python (cameras, and the webcam scan of the mapping), without its FFmpeg library, which is left out | Apache-2.0; others in its LICENSE-3RD-PARTY.txt | https://github.com/opencv/opencv-python |
| numpy with OpenBLAS and the GCC runtime | BSD-3-Clause and the licences in its LICENSE.txt | https://github.com/numpy/numpy |
| glfw (pyGLFW) and GLFW | MIT / zlib | https://github.com/FlorianRhiem/pyGLFW, https://github.com/glfw/glfw |
| SpoutGL and Spout | BSD-3-Clause / BSD-2-Clause | https://github.com/jlai/Python-SpoutGL, https://github.com/leadedge/Spout2 |
| LinkPython-extern 1.3.0 with Ableton Link and Asio (tempo shared over the network) | wrapper: Unlicense; **Ableton Link: GPL-2.0-or-later**, used here under version 3 of the GPL, which may be combined with the AGPL-3.0; Asio BSL-1.0; pybind11 BSD-3-Clause | https://github.com/thegamecracks/link-python, https://github.com/Ableton/link; the exact source is in `EntheoLoom-Setup-sources.zip` |
| moderngl, glcontext, cffi, cramjam, mido, python-rtmidi (with RtMidi) | MIT (cffi MIT-0) | their pages on https://pypi.org |
| Pillow, PyOpenGL, SoundCard, python-snappy, pycparser, packaging | MIT-CMU, BSD, BSD, BSD, BSD, Apache-2.0 or BSD-2-Clause | their pages on https://pypi.org |
| Microsoft Visual C++ runtime files (`vcruntime140*.dll`, `msvcp140.dll`, `msvcr120.dll`), as they come with CPython, numpy, glfw and LinkPython-extern | Microsoft's redistributable terms | not open source; redistribution with a program is allowed |

If you pass the setup file on, pass on these notices and `EntheoLoom-Setup-sources.zip` with it: the GPL asks everyone who
distributes FFmpeg, x264 and Ableton Link to offer the source they were built from. The workflow that builds the setup file makes that
archive from the very files it built ffmpeg from, and adds the source package of LinkPython-extern. The setup program itself is
made with Inno Setup by Jordan Russell and Martijn Laan (https://jrsoftware.org/files/is/license.txt).

## Packages

Apart from the ISF starter shaders below, the EntheoLoom source does not bundle any of these. They are installed by `pip` (or by you) and keep their own licences. The
licences below are as declared by each project when this file was written (December 2026); check the project for
the current terms before you redistribute anything.

| Package | Used for | Licence |
|---|---|---|
| moderngl | OpenGL rendering | MIT |
| glfw (pyGLFW) and GLFW | windows and input | MIT / zlib |
| numpy | arrays, the drum classifier | BSD-3-Clause |
| Pillow | images | MIT-CMU (HPND) |
| PyAV (`av`) (tests only) | FFmpeg's own reader, to compare Stage's with | BSD-3-Clause; its wheels contain FFmpeg under the GPL |
| python-snappy | Hap frame decompression | BSD-3-Clause |
| PyOpenGL | compressed texture uploads | BSD-style |
| SoundCard | loopback and microphone capture | BSD-3-Clause |
| mido, python-rtmidi | MIDI | MIT |
| LinkPython-extern (optional) | Ableton Link: tempo, beat and bar shared over the network | wrapper Unlicense; it contains Ableton Link, GPL-2.0-or-later (or a commercial licence from Ableton), used under GPL version 3 |
| SpoutGL (optional) | Spout texture sharing on Windows | see the project |
| opencv-python (optional) | cameras as live sources, mapping with a webcam | Apache-2.0 |
| pywinpty (optional) | one assistant back end on Windows | MIT |
| torch, transformers (optional) | cut-outs and depth maps at import | BSD-3-Clause / Apache-2.0 |
| pytest, playwright (tests only) | test suite | MIT / Apache-2.0 |

## External programs

- **FFmpeg** (LGPL or GPL depending on the build; the one in the Windows setup file is GPL-2.0-or-later) is called as a separate program for encoding. EntheoLoom needs a
  build that includes the Hap encoder.

## Formats

- **Hap** is an open video codec by Vidvox (https://hap.video). EntheoLoom contains its own reader for Hap frames,
  written from the public specification.

- **Art-Net**: Art-Net(TM) Designed by and Copyright Artistic Licence. EntheoLoom builds and reads ArtDmx packets with
  its own code (`stage/lights/protocol.py`), written from the public Art-Net 4 specification.
- **sACN / ANSI E1.31** (ESTA): own code as well. The packet layout was checked against the constants of ETC's open
  sACN library (Apache-2.0); none of its code is included.

## ISF starter shaders (bundled)

`stage/isf_starter/` holds 20 shader files copied unchanged from Vidvox's ISF-Files collection
(https://github.com/Vidvox/ISF-Files, commit 395072d): MIT License, "Copyright (c) 2018" (the notice names no holder; the
repository is Vidvox's). The licence text is in `stage/isf_starter/LICENSE.txt`, and who wrote each file in
`stage/isf_starter/CREDITS.md`. One of them contains the simplex noise function of Ashima Arts and Stefan Gustavson
(https://github.com/ashima/webgl-noise), also MIT; its notice is in the same licence file.

ISF, the Interactive Shader Format, is an open specification by Vidvox (https://github.com/mrRay/ISF_Spec). EntheoLoom has its
own reader, written from the specification.

## Music in the documentation videos

These two videos contain other people's music. They are for non-commercial use only and carry the licence of their music, not
the licence of the code. Leave them out of a commercial copy of this repository.

| Video | Music | Licence | Changes |
|---|---|---|---|
| `docs/media/new_footage_sync.mp4` | ["Devoid Of Gravity"](https://ektoplazm.com/free-music/cybernetika-colossus) by Cybernetika, from *Colossus* (Ektoplazm, 2011) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) | 20-second excerpt, fades at both ends |
| `docs/media/demo_gwaneum.mp4` | ["24 Ghosts III"](https://archive.org/details/nine-inch-nails-ghosts-i-iv-2008-web) by Nine Inch Nails, from *Ghosts I-IV* | [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/) | see [DEMO_CLIPS.md](docs/DEMO_CLIPS.md) |

## Models downloaded at import time (optional features)

Only fetched if you use cut-outs or depth maps. Details and exact licence quotes: `loopkit/MODELS.md`.

- SAM 2.1 (hiera small), Meta: Apache-2.0.
- Depth Anything V2 Small: Apache-2.0.

## Optional senses (voice, lyrics, raised hands)

Not bundled; used only if you install them.

- Silero VAD (the voice model, from the `silero-vad` package): MIT.
- ONNX Runtime: MIT.
- faster-whisper: MIT. The Whisper model weights it downloads: MIT (OpenAI).
- MediaPipe and its pose landmarker model: Apache-2.0.

## Live hands: the hand model

The Windows setup file brings one model file, `hand_landmarker.task` (7,819,105 bytes, SHA-256
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`), unchanged; from a source checkout it is loaded only when you
ask for it (`python -m stage.livehands.model`). It is not in this repository, and not part of Lean Mode.

- MediaPipe Hand Landmarker (Full), float16, version 1, by Google: Apache-2.0. Where that is stated: Google's model card,
  [Hand Tracking (Lite/Full) with Fairness, Oct 2021](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf),
  page 2 ("Licensed under Apache License, Version 2.0"), and the [publisher's page on Hugging Face](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full).
  Google's [guide page](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) itself names no licence for the model.
  The licence text is in `installer/windows/licences/hand-landmarker.txt` and in the installed `licences` folder.
- The model card says what it is for: research and entertainment, not decisions about human life, and no surveillance or
  recognition of persons. It also says that gloves, jewellery, things held in the hand and low light make it worse.
- The numbers that say how the two networks are fed and read (anchor grid, square round the hand) follow MediaPipe's published
  graphs (Apache-2.0). They are written anew in `stage/livehands/track.py` and run with OpenCV (Apache-2.0); MediaPipe's program is not bundled; Stage uses it if you have
  installed the package `mediapipe` (Apache-2.0) yourself, because it is quicker.

## Optional model-making tools (shape-forge)

Not bundled; used only if you make models with `shape-forge/`.

- Sculta (`sculta-3d` on npm, pinned in `shape-forge/package.json`): GPL-3.0. A separate program run through Node;
  none of its code is copied into EntheoLoom or into the models it makes.
- Smithsonian Open Access 3D scans: CC0 (public domain dedication). Fetched on request into `shape-forge/scans/`;
  none are included. Each fetch saves the record it came from beside the model.

## Data the drum detector was trained on

See `stage/models/README.md`.
