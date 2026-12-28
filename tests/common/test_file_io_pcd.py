from __future__ import annotations

import numpy as np
import pytest

import vedo

POINTS = np.array([[1, 2, 3], [5, 6, 7], [-1, 0.5, 9]], dtype=np.float32)


def _write_pcd(path, fields, dtype, encoding) -> None:
    """Write POINTS with PCL's header, the other fields are filled with 42."""
    names = fields.split()
    data = np.full(len(POINTS), 42, dtype=[(str(i), t) for i, t in enumerate(dtype)])
    for i, name in enumerate(names):
        if name in "xyz":
            data[str(i)] = POINTS[:, "xyz".index(name)]
    types = [data.dtype[i] for i in range(len(names))]
    header = [
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        f"FIELDS {fields}",
        "SIZE " + " ".join(str(t.base.itemsize) for t in types),
        "TYPE " + " ".join(t.base.kind.upper() for t in types),
        "COUNT " + " ".join(str(int(np.prod(t.shape))) for t in types),
        f"WIDTH {len(POINTS)}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {len(POINTS)}",
        f"DATA {encoding}",
    ]
    body = data.tobytes()
    if encoding == "ascii":
        rows = (np.concatenate([np.atleast_1d(v) for v in row]) for row in data)
        body = "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()
    path.write_bytes("\n".join(header).encode() + b"\n" + body)


@pytest.mark.parametrize("encoding", ["ascii", "binary"])
@pytest.mark.parametrize(
    "fields, dtype",
    [
        ("x y z", ["<f4"] * 3),
        ("x y z rgb", ["<f4"] * 3 + ["<u4"]),
        ("intensity x y z", ["<u2"] + ["<f8"] * 3),
        ("_ x y z _ ring", [("u1", 4)] + ["<f4"] * 3 + [("u1", 4), "<u2"]),
    ],
    ids=["xyz", "color-last", "intensity-first", "padding"],
)
def test_load_pcd(tmp_path, encoding, fields, dtype) -> None:
    path = tmp_path / "cloud.pcd"
    _write_pcd(path, fields, dtype, encoding)

    np.testing.assert_array_equal(vedo.load(path).vertices, POINTS)


def test_load_pcd_compressed_is_reported(tmp_path) -> None:
    path = tmp_path / "cloud.pcd"
    _write_pcd(path, "x y z", ["<f4"] * 3, "binary_compressed")

    with pytest.raises(ValueError, match="binary_compressed"):
        vedo.load(path)
