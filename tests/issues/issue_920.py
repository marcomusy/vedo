"""PR #1379 preserves faces and sharp corners in cut_with_box().

The gray outlines mark the clipping box and its intersection with the grid.
"""
from math import isclose

from vedo import Cube, Grid, Mesh, Plotter, Rectangle, Text2D
import vedo.vtkclasses as vtki

bounds = [-1, 1, -1, 1, -1, 1]


def old_cut(mesh):
    """Reproduce the single implicit box used before PR #1379."""
    box = vtki.new("Box")
    box.SetBounds(bounds)
    clip = vtki.new("ClipPolyData")
    clip.SetInputData(mesh.dataset)
    clip.SetClipFunction(box)
    clip.InsideOutOn()
    clip.Update()
    return Mesh(clip.GetOutput())


if __name__ == "__main__":
    plt = Plotter(shape=(2, 2), size=(960, 840), sharecam=False, title="cut_with_box | #920")
    # All cube vertices lie on the box. Only the center of the grid lies inside.
    for row, source in enumerate([Cube(side=2), Grid(s=(4, 4), res=(2, 2))]):
        before = old_cut(source)
        after = source.clone().cut_with_box(bounds)
        expected = 24 if row == 0 else 4

        for col, result in enumerate([before, after]):
            area = result.clone().triangulate().area() if result.ncells else 0
            if col:
                assert isclose(area, expected, abs_tol=1e-6), area

            result.wireframe(False).c("turquoise" if col else "tomato")
            if row == 0:
                result.lighting("default", ambient=0.35)
                outline = Cube(side=2).wireframe()
                for obj in (outline, result):
                    obj.rotate_x(-25).rotate_y(35)
                case = "Cube on box faces"
            else:
                outline = Rectangle((-1, -1), (1, 1)).wireframe().z(0.01)
                result.lighting("off")
                case = "Grid through box"

            method = "cut_with_box()" if col else "Before #1379"
            label = Text2D(f"{method}\n{case}  |  Area {area:g} of {expected}", pos="top-left")
            plt.at(2 * row + col).show(
                result, outline.c("gray").lw(2), label, zoom=0.85, interactive=False
            )
    plt.interactive().close()
