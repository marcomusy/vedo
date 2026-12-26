"""Tests for the k3d notebook backend, with k3d replaced by a mock."""

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

import vedo


@pytest.mark.parametrize("on", ["points", "cells", "mesh", "uchar"])
def test_k3d_direct_colors(monkeypatch, on):
    k3d = MagicMock()
    monkeypatch.setitem(sys.modules, "k3d", k3d)
    monkeypatch.setattr(vedo.settings, "default_backend", "vtk")

    red, red_int = (255, 0, 0, 255), 0xFF0000
    if on == "points":
        obj = vedo.Points([[0, 0, 0], [1, 0, 0]])
        obj.pointcolors = [red, red]
        factory = k3d.points
    else:
        obj = vedo.Mesh([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]])
        if on == "cells":
            obj.cellcolors = [red]
        elif on == "mesh":
            obj.pointcolors = [red, red, red]
        else:  # as read from a .ply file: uchar scalars, default color mode
            rgb = np.array([red[:3]] * 3, dtype=np.uint8)
            obj.pointdata["RGB"] = rgb
            obj.pointdata.select("RGB")
            obj.mapper.SetColorModeToDefault()
        factory = k3d.mesh

    plt = vedo.Plotter(offscreen=True)
    try:
        plt.show(obj, interactive=False)
        vedo.backends.start_k3d([obj])
        colors = factory.call_args.kwargs["colors"]
    finally:
        plt.close()
    assert list(colors) == [red_int] * obj.npoints


def test_k3d_keeps_one_color_per_face(monkeypatch):
    k3d = MagicMock()
    monkeypatch.setitem(sys.modules, "k3d", k3d)
    monkeypatch.setattr(vedo.settings, "default_backend", "vtk")

    # a Cube has its own 4 vertices on each of the 6 faces
    cube = vedo.Cube()
    cube.cellcolors = [(40 * i, 0, 0, 255) for i in range(6)]

    plt = vedo.Plotter(offscreen=True)
    try:
        plt.show(cube, interactive=False)
        vedo.backends.start_k3d([cube])
        _, faces = k3d.mesh.call_args.args
        colors = np.asarray(k3d.mesh.call_args.kwargs["colors"])
    finally:
        plt.close()
    assert np.asarray(faces).shape == (12, 3)
    assert set(colors.tolist()) == {(40 * i) << 16 for i in range(6)}
    assert all(len(set(colors[face].tolist())) == 1 for face in faces)
