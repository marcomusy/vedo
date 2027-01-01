from __future__ import annotations

import os

import numpy as np
import pytest

import vedo
import vedo.vtkclasses as vtki
from vedo import utils


def test_ply_writer_converts_texture_coordinates_without_mutating(tmp_path) -> None:
    cube = vedo.Cube()
    original_tcoords = cube.dataset.GetPointData().GetTCoords()
    tcoords = utils.numpy2vtk(
        np.asarray(utils.vtk2numpy(original_tcoords), dtype=np.float64)
    )
    cube.dataset.GetPointData().SetTCoords(tcoords)

    assert cube.dataset.GetPointData().GetTCoords().GetDataType() != vtki.VTK_FLOAT

    output = tmp_path / "cube.ply"
    vedo.write(cube, output)

    assert output.exists()
    assert cube.dataset.GetPointData().GetTCoords().GetDataType() != vtki.VTK_FLOAT


def test_box_texture_coordinates_are_float() -> None:
    tcoords = vedo.Cube().dataset.GetPointData().GetTCoords()

    assert tcoords.GetDataType() == vtki.VTK_FLOAT


@pytest.mark.parametrize("extension", ["obj", "off"])
def test_write_triangle_strip_and_polygon(tmp_path, extension) -> None:
    vertices = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1]]
    lines = [[0, 1], [1, 4]]
    mesh = vedo.Mesh([vertices, [[1, 4, 5, 3]], lines, [[0, 1, 2, 3]]])
    output = tmp_path / f"strip.{extension}"
    vedo.write(mesh, output)

    restored = vedo.load(output)
    assert restored.cells == [[1, 4, 5, 3], [0, 1, 2], [2, 1, 3]]
    if extension == "obj":
        assert restored.lines == lines
    else:
        assert output.read_text().splitlines()[1] == "6 3 0"
    assert mesh.dataset.GetNumberOfStrips() == 1
    assert mesh.cells == [[1, 4, 5, 3]]


@pytest.mark.parametrize(
    ("name", "options", "expected"),
    [("a.mp4", "", True), ("a.mp4", " -c:v copy", False), ("a.gif", "", False)],
)
def test_ffmpeg_video_pixel_format(monkeypatch, name, options, expected) -> None:
    # Not all players open yuv444p, which ffmpeg picks for png images (see issue #210).
    commands = []
    monkeypatch.setattr(os, "system", lambda cmd: commands.append(cmd) or 0)

    video = vedo.Video(name, backend="ffmpeg")
    video.options += options
    video.close()

    assert ("-pix_fmt yuv420p" in commands[0]) is expected
