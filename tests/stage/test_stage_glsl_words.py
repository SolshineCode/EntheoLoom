"""Every shader keeps to words that GLSL leaves free. NVIDIA's compiler lets reserved words pass, others refuse the whole shader, and the look is missing on those computers."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RESERVED = set("""common partition active asm class union enum typedef template this resource goto inline noinline public static extern external interface long short half fixed unsigned superp input output
hvec2 hvec3 hvec4 fvec2 fvec3 fvec4 sampler3DRect filter sizeof cast namespace using row_major attribute varying coherent volatile restrict readonly writeonly atomic_uint sample subroutine patch""".split())
# (from 4.00 on `sample` and the others of the last line are words of the language)
DECLARED = re.compile(r"\b(?:float|int|uint|bool|u?i?vec[234]|bvec[234]|mat[234](?:x[234])?|sampler\w+)\s+((?:\w+\s*(?:\[[^\]]*\])?\s*(?:=[^;,(){}]*(?:\([^;{}]*?\))?[^;,{}]*)?,\s*)*\w+)")


def shaders():
    for f in sorted((ROOT / "stage").rglob("*.py")):
        for m in re.finditer(r'"""(.*?)"""', f.read_text("utf-8"), re.S):
            if re.search(r"#version|\bvec[234]\s*\(|gl_FragCoord|\bvoid main", m[1]):
                yield f.relative_to(ROOT).as_posix(), re.sub(r"//[^\n]*|/\*.*?\*/", " ", m[1], flags=re.S)


def names(glsl):
    out = set()
    for m in DECLARED.finditer(glsl):
        out |= set(re.findall(r"(?:^|,)\s*(\w+)", m[1]))
    return out


def test_the_search_finds_them():
    assert "cast" in names("uniform vec4 palms; uniform vec2 cast; uniform vec2 lift;") and "sample" in names("float a = f(b), sample = 1.0;")
    assert len(list(shaders())) > 40


def test_no_shader_uses_a_reserved_word_as_a_name():
    bad = {(f, n) for f, glsl in shaders() for n in names(glsl) & RESERVED}
    assert not bad, bad
