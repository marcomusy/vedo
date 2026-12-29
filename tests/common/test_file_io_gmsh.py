from __future__ import annotations

import numpy as np

import vedo

HEADER = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
6
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 2 0 0
6 2 1 0
$EndNodes
"""


def test_gmsh_skips_point_and_line_elements_and_keeps_quads(tmp_path):
    path = tmp_path / "mesh.gmsh"
    path.write_text(
        HEADER
        + """$Elements
5
1 15 2 0 1 1
2 1 2 0 1 1 2
3 2 2 0 1 1 2 3
4 2 2 0 1 1 3 4
5 3 2 0 1 2 5 6 3
$EndElements
""",
        encoding="utf-8",
    )

    mesh = vedo.load(path)

    assert [list(c) for c in mesh.cells] == [[0, 1, 2], [0, 2, 3], [1, 4, 5, 2]]
    assert np.isclose(mesh.area(), 2.0)
