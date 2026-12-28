from __future__ import annotations

import numpy as np
import pytest

import vedo

VERTICES = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
FACES = [[0, 1, 2], [0, 2, 3]]


@pytest.mark.parametrize(
    "header, vertex_extra, face_extra",
    [
        ("OFF\n4 2 0\n", "", ""),
        ("OFF\n4 2 0\n", "", " 255 0 0"),
        ("OFF\n4 2 0\n", "", " 1.0 0.5 0.0 1.0"),
        ("COFF\n4 2 0\n", " 255 0 0 255", ""),
        ("NOFF\n4 2 0\n", " 0 0 1", ""),
        ("OFF 4 2 0\n", "", ""),
        ("OFF # header\n4 2 0 # counts\n \n", " # vertex", " # face"),
    ],
    ids=[
        "plain",
        "face-rgb-int",
        "face-rgba-float",
        "vertex-colors",
        "vertex-normals",
        "counts-on-header-line",
        "comments",
    ],
)
def test_load_off(tmp_path, header, vertex_extra, face_extra) -> None:
    text = header
    for v in VERTICES:
        text += " ".join(map(str, v)) + vertex_extra + "\n"
    for f in FACES:
        text += "3 " + " ".join(map(str, f)) + face_extra + "\n"
    path = tmp_path / "square.off"
    path.write_text(text, encoding="utf-8")

    mesh = vedo.load(path)

    np.testing.assert_array_equal(mesh.vertices, VERTICES)
    assert [list(c) for c in mesh.cells] == FACES
