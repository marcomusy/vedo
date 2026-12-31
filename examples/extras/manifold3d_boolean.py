"""Booleans with manifold3d
Boxes with coplanar faces"""
import numpy as np
from vedo import Box, Mesh, Plotter, Axes

try:
    import manifold3d as m3d
except ModuleNotFoundError:
    print("Skipping example. Install manifold3d with 'pip install manifold3d'.")
    exit(0)


def to_manifold(mesh):
    """Convert a closed, consistently oriented vedo mesh to a solid."""
    # Merge coincident vertices so adjacent triangles share their edges.
    m = mesh.clone().clean().triangulate()
    faces = np.asarray(m.cells, dtype=np.uint32)
    solid = m3d.Manifold(m3d.Mesh(m.vertices, faces))
    if solid.status() != m3d.Error.NoError:
        raise ValueError(f"Invalid input mesh ({solid.status()})")
    return solid


# The unit boxes overlap by 0.2 along x. Keep their y and z faces exactly
# coplanar, a difficult case for VTK's boolean filters (vedo issue #739).
left = Box(pos=(-0.4, 0, 0)).c("blue5").wireframe().lw(3)
right = Box(pos=(0.4, 0, 0)).c("orange5").wireframe().lw(3)
a, b = to_manifold(left), to_manifold(right)

axes = Axes(xrange=(-1, 1), yrange=(-0.5, 0.5), zrange=(-0.5, 0.5))

plt = Plotter(shape=(1, 4), interactive=False)
plt.at(0).show(left, right, axes, __doc__, azimuth=25, elevation=20)

operations = [
    ("Union", a + b, "green5"),
    ("Intersection", a ^ b, "purple5"),
    ("Difference (left minus right)", a - b, "blue5"),
]
for i, (name, solid, color) in enumerate(operations, start=1):
    data = solid.to_mesh()
    result = Mesh([data.vert_properties[:, :3], data.tri_verts]).c(color).flat()
    label = f"{name}\nVolume = {result.volume():.4f}"
    plt.at(i).show(result, label, axes, resetcam=False)

plt.interactive().close()
