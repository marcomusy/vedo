#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np

import vedo
from vedo.file_io.loaders import loadImageData


def test_volume_is_read_back_from_vtk_file(tmp_path: Path) -> None:
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    volume = vedo.Volume(data, origin=(1, 2, 3), spacing=(0.5, 1, 2))
    volume.pointdata["second"] = np.arange(60) * 2.0
    volume.pointdata.select("input_scalars")
    volume.celldata["cells"] = np.arange(24)
    vtk_file = tmp_path / "scan.tif.vtk"
    volume.write(vtk_file)

    loaded = vedo.Volume(vtk_file)
    assert np.array_equal(loaded.tonumpy(), data)
    assert tuple(loaded.origin()) == (1, 2, 3)
    assert tuple(loaded.spacing()) == (0.5, 1, 2)
    assert np.array_equal(loaded.pointdata["second"], np.arange(60) * 2.0)
    assert np.array_equal(loaded.celldata["cells"], np.arange(24))

    # load() and Mesh() still return the outer surface
    assert isinstance(vedo.load(vtk_file), vedo.Mesh)
    assert vedo.Mesh(vtk_file).npoints == 54


def test_load_image_data_from_vtk_file_of_a_mesh(tmp_path: Path) -> None:
    vtk_file = tmp_path / "mesh.vtk"
    vedo.Cube().write(vtk_file)
    assert loadImageData(vtk_file) is None
