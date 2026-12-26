#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import vedo
from vedo.file_io.loaders import loadGaussianCube, loadImageData


def test_constructors_accept_pathlib_paths(tmp_path, monkeypatch) -> None:
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    vedo.TetMesh([points, [[0, 1, 2, 3]]]).write(tmp_path / "tet.vtk")
    assert vedo.TetMesh(tmp_path / "tet.vtk").ncells == 1
    assert vedo.UnstructuredGrid(tmp_path / "tet.vtk").npoints == 4

    x, y, z = np.mgrid[0:2, 0:3, 0:4]
    vedo.StructuredGrid([x, y, z]).write(tmp_path / "sg.vts")
    assert vedo.StructuredGrid(tmp_path / "sg.vts").npoints == 2 * 3 * 4
    vedo.RectilinearGrid([[0, 1], [0, 1, 3], [0, 5]]).write(tmp_path / "rg.vtr")
    assert vedo.RectilinearGrid(tmp_path / "rg.vtr").npoints == 2 * 3 * 2

    vedo.Image(np.zeros((2, 2, 3), dtype=np.uint8)).write(tmp_path / "tex.png")
    cube = vedo.Cube().texture(tmp_path / "tex.png")
    assert cube.actor.GetTexture() is not None

    # assemblies are stored pickled
    monkeypatch.setenv("VEDO_ALLOW_UNSAFE_PICKLE", "1")
    vedo.Assembly([vedo.Cube(), vedo.Sphere()]).write(tmp_path / "asm.npy")
    assert len(vedo.Assembly(tmp_path / "asm.npy").unpack()) == 2

    vedo.LinearTransform().translate([1, 2, 3]).write(tmp_path / "lin.mat")
    linear = vedo.LinearTransform(tmp_path / "lin.mat")
    assert np.allclose(linear.T.GetPosition(), [1, 2, 3])

    warp = vedo.NonLinearTransform()
    warp.source_points = points
    warp.target_points = (np.array(points) + [0, 0, 1]).tolist()
    warp.write(tmp_path / "warp.mat")
    assert len(vedo.NonLinearTransform(tmp_path / "warp.mat").source_points) == 4


@pytest.mark.skip(reason="test data file not available")
def test_load_cube_returns_image_data_and_volume() -> None:

    image = loadImageData(vedo.dataurl+"methane-den.cube")
    assert image is not None
    assert image.GetClassName() == "vtkImageData"
    assert image.GetDimensions() == (80, 80, 80)
    assert image.GetPointData().GetScalars() is not None

    volume = vedo.load(vedo.dataurl+"methane-den.cube")
    assert isinstance(volume, vedo.Volume)
    assert tuple(volume.dimensions()) == (80, 80, 80)

    poly, cube_volume = loadGaussianCube(vedo.dataurl+"methane-den.cube", b_scale=20, hb_scale=20)
    assert isinstance(poly, vedo.Mesh)
    assert poly.npoints == 5
    assert isinstance(cube_volume, vedo.Volume)
    assert tuple(cube_volume.dimensions()) == (80, 80, 80)
    assert "atom_type" in poly.pointdata.keys()
