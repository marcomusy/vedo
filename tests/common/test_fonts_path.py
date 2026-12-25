from __future__ import annotations

import sys

import pytest

import vedo


def _make_fonts_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "TestFont.ttf").write_bytes(b"")
    return path


@pytest.fixture
def no_fonts_anywhere(tmp_path, monkeypatch):
    """Point every fonts candidate at a directory without a fonts/ subdir."""
    pkg = tmp_path / "pkg"
    exe_dir = tmp_path / "exe"
    cwd = tmp_path / "cwd"
    for directory in (pkg, exe_dir, cwd):
        directory.mkdir()
    monkeypatch.setattr(vedo, "installdir", str(pkg))
    monkeypatch.setattr(sys, "argv", [str(exe_dir / "vedo")])
    monkeypatch.chdir(cwd)
    return tmp_path


def test_fonts_path_falls_back_to_dot_when_no_fonts_dir(no_fonts_anywhere):
    assert vedo._find_fonts_path() == "."


def test_fonts_path_prefers_packaged_fonts_dir(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    _make_fonts_dir(pkg / "fonts")
    monkeypatch.setattr(vedo, "installdir", str(pkg))
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "exe")])
    monkeypatch.chdir(tmp_path)
    assert vedo._find_fonts_path() == str(pkg / "fonts")


def test_fonts_path_uses_cwd_fonts_dir(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    monkeypatch.setattr(vedo, "installdir", str(pkg))
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "exe")])
    monkeypatch.chdir(tmp_path)
    _make_fonts_dir(tmp_path / "fonts")
    assert vedo._find_fonts_path() == str(tmp_path / "fonts")
