#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
from collections import Counter
from collections.abc import MutableSequence
from typing import Any
from typing_extensions import Self

import numpy as np

import vedo.vtkclasses as vtki  # a wrapper for lazy imports

import vedo
from vedo.core import input as input_utils
from vedo.colors import get_color
from vedo.pointcloud import Points
from vedo.utils import buildPolyData, is_sequence, mag, precision
from vedo.utils import numpy2vtk, vtk2numpy, OperationNode
from vedo.visual import MeshVisual
from .metrics import MeshMetricsMixin

__docformat__ = "google"

__doc__ = """
Submodule to work with polygonal meshes

![](https://vedo.embl.es/images/advanced/mesh_smoother2.png)
"""

__all__ = ["Mesh"]


def _orient_outwards(polydata):
    """
    Make the faces of closed surfaces point outwards.

    The VTK extrusion filters use the input faces as they are for both caps,
    so one of the two caps, and sometimes the sides, point inwards.
    """
    if not polydata.GetNumberOfPolys():
        return polydata  # no caps, for example from an extruded line
    pdnorm = vtki.new("PolyDataNormals")
    pdnorm.SetInputData(polydata)
    pdnorm.ComputePointNormalsOff()
    pdnorm.ComputeCellNormalsOn()  # else the filter does nothing
    pdnorm.SplittingOff()
    pdnorm.NonManifoldTraversalOff()  # where a shape touches itself
    pdnorm.AutoOrientNormalsOn()
    pdnorm.Update()
    out = pdnorm.GetOutput()
    out.GetCellData().RemoveArray("Normals")
    return out


####################################################
class Mesh(MeshVisual, Points, MeshMetricsMixin):
    """
    Build an instance of object `Mesh` derived from `vedo.PointCloud`.
    """

    @property
    def vertex_normals(self) -> np.ndarray:
        """Retrieve vertex normals as a numpy array.

        Missing normals are computed from topology for polygonal surfaces and
        with PCA for point- or line-only meshes.
        """
        if self.dataset.GetNumberOfPolys() or self.dataset.GetNumberOfStrips():
            return MeshMetricsMixin.vertex_normals.fget(self)
        return super().vertex_normals

    def __init__(self, inputobj=None, c="gold", alpha=1):
        """
        Initialize a ``Mesh`` object.

        Args:
            inputobj (str, vtkPolyData, vtkActor, vedo.Mesh):
                If inputobj is `None` an empty mesh is created.
                If inputobj is a `str` then it is interpreted as the name of a file to load as mesh.
                If inputobj is an `vtkPolyData` or `vtkActor` or `vedo.Mesh`
                then a shallow copy of it is created.
                If inputobj is a `vedo.Mesh` then a shallow copy of it is created.

        Examples:
            - [buildmesh.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/buildmesh.py)
            (and many others!)

            ![](https://vedo.embl.es/images/basic/buildmesh.png)
        """
        super().__init__()

        self.name = "Mesh"

        if inputobj is None:
            pass

        elif isinstance(inputobj, vtki.vtkPolyData):
            self.dataset = inputobj
            if self.dataset.GetNumberOfCells() == 0:
                carr = vtki.vtkCellArray()
                for i in range(inputobj.GetNumberOfPoints()):
                    carr.InsertNextCell(1)
                    carr.InsertCellPoint(i)
                self.dataset.SetVerts(carr)

        elif isinstance(inputobj, Mesh):
            self.dataset = inputobj.dataset

        elif is_sequence(inputobj):
            ninp = len(inputobj)
            if ninp == 4:  # assume input is [vertices, faces, lines, strips]
                self.dataset = buildPolyData(
                    inputobj[0], inputobj[1], inputobj[2], inputobj[3]
                )
            elif ninp == 3:  # assume input is [vertices, faces, lines]
                self.dataset = buildPolyData(inputobj[0], inputobj[1], inputobj[2])
            elif ninp == 2:  # assume input is [vertices, faces]
                self.dataset = buildPolyData(inputobj[0], inputobj[1])
            elif ninp == 1:  # assume input is [vertices]
                self.dataset = buildPolyData(inputobj[0])
            else:
                vedo.logger.error("input must be a list of max 4 elements.")
                raise ValueError()

        elif isinstance(inputobj, vtki.vtkActor):
            self.dataset.DeepCopy(inputobj.GetMapper().GetInput())
            v = inputobj.GetMapper().GetScalarVisibility()
            self.mapper.SetScalarVisibility(v)
            pr = vtki.vtkProperty()
            pr.DeepCopy(inputobj.GetProperty())
            self.actor.SetProperty(pr)
            self.properties = pr

        elif isinstance(inputobj, (vtki.vtkStructuredGrid, vtki.vtkRectilinearGrid)):
            gf = vtki.new("GeometryFilter")
            gf.SetInputData(inputobj)
            gf.Update()
            self.dataset = gf.GetOutput()

        elif input_utils.is_path_like(inputobj):
            inputobj = input_utils.as_path(inputobj)
            self.dataset = vedo.file_io.load(inputobj).dataset
            self.filename = inputobj

        elif "meshlab" in str(type(inputobj)):
            self.dataset = vedo.external.meshlab2vedo(inputobj).dataset

        elif "meshlib" in str(type(inputobj)):
            import meshlib.mrmeshnumpy as mrmeshnumpy  # type: ignore

            self.dataset = buildPolyData(
                mrmeshnumpy.getNumpyVerts(inputobj),
                mrmeshnumpy.getNumpyFaces(inputobj.topology),
            )

        elif "trimesh" in str(type(inputobj)):
            self.dataset = vedo.external.trimesh2vedo(inputobj).dataset

        elif "meshio" in str(type(inputobj)):
            if len(inputobj.cells) > 0:
                mcells = []
                for cellblock in inputobj.cells:
                    if cellblock.type in ("triangle", "quad"):
                        mcells += cellblock.data.tolist()
                self.dataset = buildPolyData(inputobj.points, mcells)
            else:
                self.dataset = buildPolyData(inputobj.points, None)
            # add arrays:
            try:
                if len(inputobj.point_data) > 0:
                    for k in inputobj.point_data.keys():
                        vdata = numpy2vtk(inputobj.point_data[k])
                        vdata.SetName(str(k))
                        self.dataset.GetPointData().AddArray(vdata)
            except Exception as e:
                vedo.logger.warning(
                    f"Could not add meshio point data, skip. Reason: {e}"
                )

        else:
            try:
                self.dataset = input_utils.geometry_filter_to_polydata(inputobj)
            except Exception as e:
                vedo.logger.error(f"cannot build mesh from type {type(inputobj)}: {e}")
                raise RuntimeError() from e

        self.mapper.SetInputData(self.dataset)
        self.actor.SetMapper(self.mapper)

        self.properties.SetInterpolationToPhong()
        self.properties.SetColor(get_color(c))

        if alpha is not None:
            self.properties.SetOpacity(alpha)

        self.mapper.SetInterpolateScalarsBeforeMapping(
            vedo.settings.interpolate_scalars_before_mapping
        )

        if vedo.settings.use_polygon_offset:
            self.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            pof = vedo.settings.polygon_offset_factor
            pou = vedo.settings.polygon_offset_units
            self.mapper.SetResolveCoincidentTopologyPolygonOffsetParameters(pof, pou)

        n = self.dataset.GetNumberOfPoints()
        self.pipeline = OperationNode(self, comment=f"#pts {n}")

    def _repr_html_(self):
        """
        HTML representation of the Mesh object for Jupyter Notebooks.

        Returns:
            HTML text with the image and some properties.
        """
        import io
        import base64
        from PIL import Image

        library_name = "vedo.mesh.Mesh"
        help_url = "https://vedo.embl.es/site/api/mesh/#vedo.mesh.core.Mesh"

        arr = self.thumbnail()
        im = Image.fromarray(arr)
        buffered = io.BytesIO()
        im.save(buffered, format="PNG", quality=100)
        encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
        url = "data:image/png;base64," + encoded
        image = f"<img src='{url}'></img>"

        bounds = "<br/>".join(
            [
                precision(min_x, 4) + " ... " + precision(max_x, 4)
                for min_x, max_x in zip(self.bounds()[::2], self.bounds()[1::2])
            ]
        )
        average_size = "{size:.3f}".format(size=self.average_size())

        help_text = ""
        if self.name:
            help_text += f"<b> {self.name}: &nbsp&nbsp</b>"
        help_text += (
            '<b><a href="' + help_url + '" target="_blank">' + library_name + "</a></b>"
        )
        if self.filename:
            dots = ""
            if len(self.filename) > 30:
                dots = "..."
            help_text += f"<br/><code><i>({dots}{self.filename[-30:]})</i></code>"

        pdata = ""
        if self.dataset.GetPointData().GetScalars():
            if self.dataset.GetPointData().GetScalars().GetName():
                name = self.dataset.GetPointData().GetScalars().GetName()
                pdata = (
                    "<tr><td><b> point data array </b></td><td>" + name + "</td></tr>"
                )

        cdata = ""
        if self.dataset.GetCellData().GetScalars():
            if self.dataset.GetCellData().GetScalars().GetName():
                name = self.dataset.GetCellData().GetScalars().GetName()
                cdata = (
                    "<tr><td><b> cell data array </b></td><td>" + name + "</td></tr>"
                )

        allt = [
            "<table>",
            "<tr>",
            "<td>",
            image,
            "</td>",
            "<td style='text-align: center; vertical-align: center;'><br/>",
            help_text,
            "<table>",
            "<tr><td><b> bounds </b> <br/> (x/y/z) </td><td>"
            + str(bounds)
            + "</td></tr>",
            "<tr><td><b> center of mass </b></td><td>"
            + precision(self.center_of_mass(), 3)
            + "</td></tr>",
            "<tr><td><b> average size </b></td><td>" + str(average_size) + "</td></tr>",
            "<tr><td><b> nr. points&nbsp/&nbspfaces </b></td><td>"
            + str(self.npoints)
            + "&nbsp/&nbsp"
            + str(self.ncells)
            + "</td></tr>",
            pdata,
            cdata,
            "</table>",
            "</table>",
        ]
        return "\n".join(allt)

    @property
    def edges(self):
        """Return an array containing the edges connectivity."""
        extractEdges = vtki.new("ExtractEdges")
        extractEdges.SetInputData(self.dataset)
        # eed.UseAllPointsOn()
        extractEdges.Update()
        lpoly = extractEdges.GetOutput()

        arr1d = vtk2numpy(lpoly.GetLines().GetData())
        # [nids1, id0 ... idn, niids2, id0 ... idm,  etc].

        i = 0
        conn = []
        n = len(arr1d)
        for _ in range(n):
            cell = [arr1d[i + k + 1] for k in range(arr1d[i])]
            conn.append(cell)
            i += arr1d[i] + 1
            if i >= n:
                break
        return conn  # cannot always make a numpy array of it!

    def reverse(self, cells=True, normals=False) -> Self:
        """
        Reverse the order of polygonal cells
        and/or reverse the direction of point and cell normals.

        Two flags are used to control these operations:
            - `cells=True` reverses the order of the indices in the cell connectivity list.
                If cell is a list of IDs only those cells will be reversed.
            - `normals=True` reverses the normals by multiplying the normal vector by -1
                (both point and cell normals, if present).
        """
        poly = self.dataset

        if is_sequence(cells):
            for cell in cells:
                poly.ReverseCell(cell)
            poly.GetCellData().Modified()
            return self

        rev = vtki.new("ReverseSense")
        if cells:
            rev.ReverseCellsOn()
        else:
            rev.ReverseCellsOff()
        if normals:
            rev.ReverseNormalsOn()
        else:
            rev.ReverseNormalsOff()
        rev.SetInputData(poly)
        rev.Update()
        self._update(rev.GetOutput(), reset_locators=False)
        self.pipeline = OperationNode("reverse", parents=[self])
        return self

    def to_reeb_graph(self, field_id=0):
        """
        Convert the mesh into a Reeb graph.
        The Reeb graph is a topological structure that captures the evolution
        of the level sets of a scalar field.

        Args:
            field_id (int):
                the id of the scalar field to use.

        Examples:
            ```python
            from vedo import *
            mesh = Mesh("https://discourse.paraview.org/uploads/short-url/qVuZ1fiRjwhE1qYtgGE2HGXybgo.stl")
            mesh.rotate_x(10).rotate_y(15).alpha(0.5)
            mesh.pointdata["scalars"] = mesh.coordinates[:, 2]

            printc("is_closed  :", mesh.is_closed())
            printc("is_manifold:", mesh.is_manifold())
            printc("euler_char :", mesh.euler_characteristic())
            printc("genus      :", mesh.genus())

            reeb = mesh.to_reeb_graph()
            ids = reeb[0].pointdata["Vertex Ids"]
            pts = Points(mesh.coordinates[ids], r=10)

            show([[mesh, pts], reeb], N=2, sharecam=False)
            ```
        """
        rg = vtki.new("PolyDataToReebGraphFilter")
        rg.SetInputData(self.dataset)
        rg.SetFieldId(field_id)
        rg.Update()
        gr = vedo.pyplot.DirectedGraph()
        gr.mdg = rg.GetOutput()
        gr.build()
        return gr

    def shrink(self, fraction=0.85) -> Self:
        """
        Shrink the triangle polydata in the representation of the input mesh.

        Examples:
            - [shrink.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/shrink.py)

            ![](https://vedo.embl.es/images/basic/shrink.png)
        """
        shrink = vtki.new("ShrinkPolyData")
        shrink.SetInputData(self.dataset)
        shrink.SetShrinkFactor(fraction)
        shrink.Update()
        self._update(shrink.GetOutput())
        self.pipeline = OperationNode("shrink", parents=[self])
        return self

    def cap(self, return_cap=False) -> Self:
        """
        Generate a "cap" on a clipped mesh, or caps sharp edges.

        Examples:
            - [cut_and_cap.py](https://github.com/marcomusy/vedo/tree/master/examples/advanced/cut_and_cap.py)

            ![](https://vedo.embl.es/images/advanced/cutAndCap.png)

        See also: `join()`, `join_segments()`, `slice()`.
        """
        fe = vtki.new("FeatureEdges")
        fe.SetInputData(self.dataset)
        fe.BoundaryEdgesOn()
        fe.FeatureEdgesOff()
        fe.NonManifoldEdgesOff()
        fe.ManifoldEdgesOff()
        fe.Update()

        stripper = vtki.new("Stripper")
        stripper.SetInputData(fe.GetOutput())
        stripper.JoinContiguousSegmentsOn()
        stripper.Update()

        boundary_poly = vtki.vtkPolyData()
        boundary_poly.SetPoints(stripper.GetOutput().GetPoints())
        boundary_poly.SetPolys(stripper.GetOutput().GetLines())

        rev = vtki.new("ReverseSense")
        rev.ReverseCellsOn()
        rev.SetInputData(boundary_poly)
        rev.Update()

        tf = vtki.new("TriangleFilter")
        tf.SetInputData(rev.GetOutput())
        tf.Update()

        if return_cap:
            m = Mesh(tf.GetOutput())
            m.pipeline = OperationNode(
                "cap", parents=[self], comment=f"#pts {m.dataset.GetNumberOfPoints()}"
            )
            m.name = "MeshCap"
            return m

        polyapp = vtki.new("AppendPolyData")
        polyapp.AddInputData(self.dataset)
        polyapp.AddInputData(tf.GetOutput())
        polyapp.Update()

        self._update(polyapp.GetOutput())
        self.clean()

        self.pipeline = OperationNode(
            "capped", parents=[self], comment=f"#pts {self.dataset.GetNumberOfPoints()}"
        )
        return self

    def join(self, polys=True, reset=False) -> Self:
        """
        Generate triangle strips and/or polylines from
        input polygons, triangle strips, and lines.

        Input polygons are assembled into triangle strips only if they are triangles;
        other types of polygons are passed through to the output and not stripped.
        Use mesh.triangulate() to triangulate non-triangular polygons prior to running
        this filter if you need to strip all the data.

        Also note that if triangle strips or polylines are present in the input
        they are passed through and not joined nor extended.
        If you wish to strip these use mesh.triangulate() to fragment the input
        into triangles and lines prior to applying join().

        Args:
            polys (bool):
                polygonal segments will be joined if they are contiguous
            reset (bool):
                reset points ordering

        Warning:
            If triangle strips or polylines exist in the input data
            they will be passed through to the output data.
            This filter will only construct triangle strips if triangle polygons
            are available; and will only construct polylines if lines are available.

        Examples:
            ```python
            from vedo import *
            c1 = Cylinder(pos=(0,0,0), r=2, height=3, axis=(1,.0,0), alpha=.1).triangulate()
            c2 = Cylinder(pos=(0,0,2), r=1, height=2, axis=(0,.3,1), alpha=.1).triangulate()
            intersect = c1.intersect_with(c2).join(reset=True)
            spline = Spline(intersect).c('blue').lw(5)
            show(c1, c2, spline, intersect.labels('id'), axes=1).close()
            ```
            ![](https://vedo.embl.es/images/feats/line_join.png)
        """
        sf = vtki.new("Stripper")
        sf.SetPassThroughCellIds(True)
        sf.SetPassThroughPointIds(True)
        sf.SetJoinContiguousSegments(polys)
        sf.SetInputData(self.dataset)
        sf.Update()
        if reset:
            poly = sf.GetOutput()
            cpd = vtki.new("CleanPolyData")
            cpd.PointMergingOn()
            cpd.ConvertLinesToPointsOn()
            cpd.ConvertPolysToLinesOn()
            cpd.ConvertStripsToPolysOn()
            cpd.SetInputData(poly)
            cpd.Update()
            poly = cpd.GetOutput()
            vpts = poly.GetCell(0).GetPoints().GetData()
            poly.GetPoints().SetData(vpts)
        else:
            poly = sf.GetOutput()

        self._update(poly)

        self.pipeline = OperationNode(
            "join", parents=[self], comment=f"#pts {self.dataset.GetNumberOfPoints()}"
        )
        return self

    def join_segments(self, closed=True, tol=1e-03) -> list:
        """
        Join line segments into contiguous lines.
        Useful to call with `triangulate()` method.

        Lines that branch, or loops that meet in a point, can be returned
        as more than one line. Isolated single segments are skipped.

        Returns:
            list of `shapes.Lines`

        Examples:
            ```python
            from vedo import *
            msh = Torus().alpha(0.1).wireframe()
            intersection = msh.intersect_with_plane(normal=[1,1,1]).c('purple5')
            slices = [s.clone().triangulate() for s in intersection.join_segments()]
            show(msh, intersection, slices, axes=1, viewup='z')
            ```
            ![](https://vedo.embl.es/images/feats/join_segments.jpg)
        """
        tol0 = tol
        vlines = []
        for outline in self.split(must_share_edge=False):
            outline.clean()
            pts = outline.coordinates
            if len(pts) < 3:
                continue
            avesize = outline.average_size()
            lines = outline.lines
            if not lines:
                continue
            tol = avesize / pts.shape[0] * tol0

            # Precompute integer grid keys (points within tol share the same key).
            pt_keys = list(map(tuple, np.round(pts / tol).astype(int)))

            # Build lookup lists keyed by grid cell. Lists (not plain dicts) are required
            # because T-junctions produce multiple segments at the same key; plain-dict
            # assignment silently drops all but the last one.
            # Store (original_index, line) so "first unconsumed" matches the original's
            # linear-scan order, reproducing identical traversal at branch points.
            fwd: dict = {}
            rev: dict = {}
            for i, line in enumerate(lines):
                k0, k1 = pt_keys[line[0]], pt_keys[line[-1]]
                if k0 not in fwd:
                    fwd[k0] = []
                fwd[k0].append((i, line))
                if k1 not in rev:
                    rev[k1] = []
                rev[k1].append((i, line))

            consumed: set = set()

            # Start open lines from one of their ends, then go on with the closed loops.
            # In this order every segment is used, also where loops meet in a point.
            counts = Counter(pt_keys[k] for line in lines for k in (line[0], line[-1]))
            starts = [k for line in lines for k in (line[0], line[-1]) if counts[pt_keys[k]] % 2]
            starts += [line[0] for line in lines]

            for k in starts:
                joinedpts = [pts[k]]

                for _ in range(len(lines)):
                    pk = pts[k]
                    cur_key = pt_keys[k]

                    # Merge fwd and rev candidates for this key, deduplicate, then sort by
                    # original segment index.  This reproduces the original's linear-scan
                    # order: for each segment (lowest index first) try the forward direction
                    # first, then reverse — matching the original's exact traversal at
                    # T-junctions and near-duplicate junction points.
                    seen_cands: set = set()
                    candidates = []
                    for orig_i, line in fwd.get(cur_key, []) + rev.get(cur_key, []):
                        if orig_i not in consumed and orig_i not in seen_cands:
                            seen_cands.add(orig_i)
                            candidates.append((orig_i, line))
                    candidates.sort(key=lambda x: x[0])

                    found = False
                    for orig_i, line in candidates:
                        if np.linalg.norm(pts[line[0]] - pk) < tol:
                            consumed.add(orig_i)
                            for m in range(1, len(line)):
                                joinedpts.append(pts[line[m]])
                            k = line[-1]
                            found = True
                            break
                        if np.linalg.norm(pts[line[-1]] - pk) < tol:
                            consumed.add(orig_i)
                            for m in reversed(range(0, len(line) - 1)):
                                joinedpts.append(pts[line[m]])
                            k = line[0]
                            found = True
                            break

                    if not found:
                        break

                if len(joinedpts) > 1 and np.ptp(joinedpts, axis=0).max() > tol:
                    newline = vedo.shapes.Line(joinedpts, closed=closed)
                    newline.clean()
                    newline.actor.SetProperty(self.properties)
                    newline.properties = self.properties
                    newline.pipeline = OperationNode(
                        "join_segments",
                        parents=[self],
                        comment=f"#pts {newline.dataset.GetNumberOfPoints()}",
                    )
                    vlines.append(newline)

        return vlines

    def join_with_strips(self, b1, closed=True) -> Self:
        """
        Join boundary lines by creating a triangle strip between them.

        Examples:
        ```python
        from vedo import *
        m1 = Cylinder(cap=False).boundaries()
        m2 = Cylinder(cap=False).boundaries().pos(0.2,0,1)
        strips = m1.join_with_strips(m2)
        show(m1, m2, strips, axes=1).close()
        ```
        """
        b0 = self.clone().join()
        b1 = b1.clone().join()

        vertices0 = b0.vertices.tolist()
        vertices1 = b1.vertices.tolist()

        lines0 = b0.lines
        lines1 = b1.lines
        m = len(lines0)
        if m != len(lines1):
            raise ValueError(
                "lines must have the same number of points\n"
                f"line has {m} points in b0 and {len(lines1)} in b1"
            )

        strips = []
        points: list[Any] = []

        for j in range(m):
            ids0j = list(lines0[j])
            ids1j = list(lines1[j])

            n = len(ids0j)
            if n != len(ids1j):
                raise ValueError(
                    "lines must have the same number of points\n"
                    f"line {j} has {n} points in b0 and {len(ids1j)} in b1"
                )

            if closed:
                ids0j.append(ids0j[0])
                ids1j.append(ids1j[0])
                vertices0.append(vertices0[ids0j[0]])
                vertices1.append(vertices1[ids1j[0]])
                n = n + 1

            strip = []  # create a triangle strip
            npt = len(points)
            for ipt in range(n):
                points.append(vertices0[ids0j[ipt]])
                points.append(vertices1[ids1j[ipt]])

            strip = list(range(npt, npt + 2 * n))
            strips.append(strip)

        return Mesh([points, [], [], strips], c="k6")

    def split_polylines(self) -> Self:
        """Split polylines into separate segments."""
        tf = vtki.new("TriangleFilter")
        tf.SetPassLines(True)
        tf.SetPassVerts(False)
        tf.SetInputData(self.dataset)
        tf.Update()
        self._update(tf.GetOutput())
        self.lw(0).lighting("default").pickable()
        self.pipeline = OperationNode(
            "split_polylines",
            parents=[self],
            comment=f"#lines {self.dataset.GetNumberOfLines()}",
        )
        return self

    def remove_all_lines(self) -> Self:
        """Remove all line elements from the mesh."""
        self.dataset.GetLines().Reset()
        return self

    def slice(self, origin=(0, 0, 0), normal=(1, 0, 0)) -> Self:
        """
        Slice a mesh with a plane and fill the contour.

        Examples:
            ```python
            from vedo import *
            msh = Mesh(dataurl+"bunny.obj").alpha(0.1).wireframe()
            mslice = msh.slice(normal=[0,1,0.3], origin=[0,0.16,0])
            mslice.c('purple5')
            show(msh, mslice, axes=1)
            ```
            ![](https://vedo.embl.es/images/feats/mesh_slice.jpg)

        See also: `join()`, `join_segments()`, `cap()`, `cut_with_plane()`.
        """
        intersection = self.intersect_with_plane(origin=origin, normal=normal)
        slices = [s.triangulate() for s in intersection.join_segments()]
        mslices = vedo.pointcloud.merge(slices)
        if mslices:
            mslices.name = "MeshSlice"
            mslices.pipeline = OperationNode(
                "slice", parents=[self], comment=f"normal = {normal}"
            )
        return mslices

    def triangulate(self, verts=True, lines=True) -> Self:
        """
        Converts mesh polygons into triangles.

        If the input mesh is only made of 2D lines (no faces) the output will be a triangulation
        that fills the internal area. The contours may be concave, and may even contain holes,
        i.e. a contour may contain an internal contour winding in the opposite
        direction to indicate that it is a hole.

        Args:
            verts (bool):
                if True, break input vertex cells into individual vertex cells (one point per cell).
                If False, the input vertex cells will be ignored.
            lines (bool):
                if True, break input polylines into line segments.
                If False, input lines will be ignored and the output will have no lines.
        """
        if self.dataset.GetNumberOfPolys() or self.dataset.GetNumberOfStrips():
            # print("Using vtkTriangleFilter")
            tf = vtki.new("TriangleFilter")
            tf.SetPassLines(lines)
            tf.SetPassVerts(verts)

        elif self.dataset.GetNumberOfLines():
            # print("Using vtkContourTriangulator")
            tf = vtki.new("ContourTriangulator")
            tf.TriangulationErrorDisplayOn()

        else:
            vedo.logger.debug("input in triangulate() seems to be void! Skip.")
            return self

        tf.SetInputData(self.dataset)
        tf.Update()
        self._update(tf.GetOutput())
        self.lw(0).lighting("default").pickable()

        self.pipeline = OperationNode(
            "triangulate",
            parents=[self],
            comment=f"#cells {self.dataset.GetNumberOfCells()}",
        )
        return self

    def laplacian_diffusion(self, array_name, dt, num_steps) -> Self:
        """
        Diffuse a scalar point array on the mesh surface using the
        cotangent-weighted Laplacian with lumped-mass-matrix normalization
        and unconditionally-stable implicit Euler time integration.

        The scheme solves M du/dt = -L u, where L is the cotangent Laplacian
        and M is the diagonal lumped mass matrix (M_ii = 1/3 * sum of adjacent
        triangle areas). This makes `dt` mesh-independent: the same `dt` produces
        the same amount of diffusion regardless of mesh resolution.

        Args:
            array_name (str): name of the point array to diffuse.
            dt (float): time step per iteration (any positive value is stable).
            num_steps (int): number of iterations.

        See also: `smooth_data()`
        [diffuse_data.py](https://github.com/marcomusy/vedo/tree/master/examples/advanced/diffuse_data.py)
        """
        try:
            from scipy.sparse import coo_matrix, diags
            from scipy.sparse.linalg import factorized
        except ImportError:
            vedo.logger.error("scipy not found. Cannot run laplacian_diffusion()")
            return self

        points = self.coordinates
        try:
            cells = np.asarray(self.cells, dtype=np.intp)
            if cells.ndim != 2 or cells.shape[1] != 3:
                raise ValueError
        except (ValueError, TypeError):
            vedo.logger.warning("laplacian_diffusion: non-triangular mesh, triangulating internally.")
            cells = np.asarray(self.clone().triangulate().cells, dtype=np.intp)

        # Cotangent-weighted Laplacian (vectorized over all triangles)
        p0, p1, p2 = points[cells[:, 0]], points[cells[:, 1]], points[cells[:, 2]]
        e01, e02, e12 = p1 - p0, p2 - p0, p2 - p1

        cross = np.cross(e01, e02)
        area2 = np.maximum(np.linalg.norm(cross, axis=1), 1e-12)
        cot0 = np.einsum("ij,ij->i", e01,  e02)  / area2  # angle at vertex 0, opposite edge 12
        cot1 = np.einsum("ij,ij->i", -e01, e12)  / area2  # angle at vertex 1, opposite edge 02
        cot2 = np.einsum("ij,ij->i", -e02, -e12) / area2  # angle at vertex 2, opposite edge 01

        n = points.shape[0]
        rows = np.concatenate([cells[:, 0], cells[:, 1],   # edge 01, weight cot2
                               cells[:, 1], cells[:, 2],   # edge 12, weight cot0
                               cells[:, 0], cells[:, 2]])  # edge 02, weight cot1
        cols = np.concatenate([cells[:, 1], cells[:, 0],
                               cells[:, 2], cells[:, 1],
                               cells[:, 2], cells[:, 0]])
        weights = 0.5 * np.concatenate([cot2, cot2, cot0, cot0, cot1, cot1])

        # Off-diagonal entries are negative; diagonal set so each row sums to zero
        L = coo_matrix((-weights, (rows, cols)), shape=(n, n)).tocsc()
        L.setdiag(-np.asarray(L.sum(axis=1)).ravel())

        # Lumped mass matrix: M_ii = 1/3 * sum of areas of adjacent triangles.
        # Normalising by M makes dt mesh-independent (proper heat-equation scaling).
        areas = area2 / 2
        mass = np.zeros(n)
        np.add.at(mass, cells[:, 0], areas / 3)
        np.add.at(mass, cells[:, 1], areas / 3)
        np.add.at(mass, cells[:, 2], areas / 3)
        M = diags(mass, format="csc")

        # Implicit Euler: (M + dt*L) u_{k+1} = M u_k — stable for any dt > 0
        A = M + dt * L
        solve = factorized(A)
        u = self.pointdata[array_name].astype(float)
        for _ in range(int(num_steps)):
            u = solve(M @ u)
        self.pointdata[array_name] = u
        return self

    def subdivide(self, n=1, method=0, mel=None) -> Self:
        """
        Increase the number of vertices of a surface mesh.

        Args:
            n (int):
                number of subdivisions.
            method (int):
                Loop(0), Linear(1), Adaptive(2), Butterfly(3), Centroid(4)
            mel (float):
                Maximum Edge Length (applicable to Adaptive method only).
        """
        triangles = vtki.new("TriangleFilter")
        triangles.SetInputData(self.dataset)
        triangles.Update()
        tri_mesh = triangles.GetOutput()
        if method == 0:
            sdf = vtki.new("LoopSubdivisionFilter")
            used = np.unique(vtk2numpy(tri_mesh.GetPolys().GetConnectivityArray()))
            if len(used) < tri_mesh.GetNumberOfPoints():
                # this filter fails if some points do not belong to any cell
                clean = vtki.new("CleanPolyData")
                clean.PointMergingOff()
                clean.SetInputData(tri_mesh)
                clean.Update()
                tri_mesh = clean.GetOutput()
        elif method == 1:
            sdf = vtki.new("LinearSubdivisionFilter")
        elif method == 2:
            sdf = vtki.new("AdaptiveSubdivisionFilter")
            if mel is None:
                mel = (
                    self.diagonal_size() / np.sqrt(self.dataset.GetNumberOfPoints()) / n
                )
            sdf.SetMaximumEdgeLength(mel)
        elif method == 3:
            sdf = vtki.new("ButterflySubdivisionFilter")
        elif method == 4:
            sdf = vtki.new("DensifyPolyData")
        else:
            vedo.logger.error(f"in subdivide() unknown method {method}")
            raise RuntimeError()

        if method != 2:
            sdf.SetNumberOfSubdivisions(n)

        sdf.SetInputData(tri_mesh)
        sdf.Update()

        self._update(sdf.GetOutput())

        self.pipeline = OperationNode(
            "subdivide",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def decimate(
        self, fraction=0.5, n=None, preserve_volume=True, regularization=0.0
    ) -> Self:
        """
        Downsample the number of vertices in a mesh to `fraction`.

        This filter preserves the `pointdata` of the input dataset. In previous versions
        of vedo, this decimation algorithm was referred to as quadric decimation.

        Args:
            fraction (float):
                the desired target of reduction.
            n (int):
                the desired number of final points
                (`fraction` is recalculated based on it).
            preserve_volume (bool):
                Decide whether to activate volume preservation which greatly
                reduces errors in triangle normal direction.
            regularization (float):
                regularize the point finding algorithm so as to have better quality
                mesh elements at the cost of a slightly lower precision on the
                geometry potentially (mostly at sharp edges).
                Can be useful for decimating meshes that have been triangulated on noisy data.

        Note:
            Setting `fraction=0.1` leaves 10% of the original number of vertices.
            Internally the VTK class
            [vtkQuadricDecimation](https://vtk.org/doc/nightly/html/classvtkQuadricDecimation.html)
            is used for this operation.

        See also: `decimate_binned()` and `decimate_pro()`.
        """
        poly = self.dataset
        if n:  # N = desired number of points
            npt = poly.GetNumberOfPoints()
            fraction = n / npt
            if fraction >= 1:
                return self

        decimate = vtki.new("QuadricDecimation")
        decimate.SetVolumePreservation(preserve_volume)
        # decimate.AttributeErrorMetricOn()
        if regularization:
            decimate.SetRegularize(True)
            decimate.SetRegularization(regularization)

        try:
            decimate.MapPointDataOn()
        except AttributeError:
            pass

        decimate.SetTargetReduction(1 - fraction)
        decimate.SetInputData(poly)
        decimate.Update()

        self._update(decimate.GetOutput())
        self.metadata["decimate_actual_fraction"] = 1 - decimate.GetActualReduction()

        self.pipeline = OperationNode(
            "decimate",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def decimate_pro(
        self,
        fraction=0.5,
        n=None,
        preserve_topology=True,
        preserve_boundaries=True,
        splitting=False,
        splitting_angle=75,
        feature_angle=0,
        inflection_point_ratio=10,
        vertex_degree=0,
    ) -> Self:
        """
        Downsample the number of vertices in a mesh to `fraction`.

        This filter preserves the `pointdata` of the input dataset.

        Args:
            fraction (float):
                The desired target of reduction.
                Setting `fraction=0.1` leaves 10% of the original number of vertices.
            n (int):
                the desired number of final points (`fraction` is recalculated based on it).
            preserve_topology (bool):
                If on, mesh splitting and hole elimination will not occur.
                This may limit the maximum reduction that may be achieved.
            preserve_boundaries (bool):
                Turn on/off the deletion of vertices on the boundary of a mesh.
                Control whether mesh boundaries are preserved during decimation.
            feature_angle (float):
                Specify the angle that defines a feature.
                This angle is used to define what an edge is
                (i.e., if the surface normal between two adjacent triangles
                is >= FeatureAngle, an edge exists).
            splitting (bool):
                Turn on/off the splitting of the mesh at corners,
                along edges, at non-manifold points, or anywhere else a split is required.
                Turning splitting off will better preserve the original topology of the mesh,
                but you may not obtain the requested reduction.
            splitting_angle (float):
                Specify the angle that defines a sharp edge.
                This angle is used to control the splitting of the mesh.
                A split line exists when the surface normals between two edge connected triangles
                are >= `splitting_angle`.
            inflection_point_ratio (float):
                An inflection point occurs when the ratio of reduction error between two iterations
                is greater than or equal to the `inflection_point_ratio` value.
            vertex_degree (int):
                If the number of triangles connected to a vertex exceeds it then the vertex will be split.

        Note:
            Setting `fraction=0.1` leaves 10% of the original number of vertices

        See also:
            `decimate()` and `decimate_binned()`.
        """
        poly = self.dataset
        if n:  # N = desired number of points
            npt = poly.GetNumberOfPoints()
            fraction = n / npt
            if fraction >= 1:
                return self

        decimate = vtki.new("DecimatePro")
        decimate.SetPreserveTopology(preserve_topology)
        decimate.SetBoundaryVertexDeletion(not preserve_boundaries)
        if feature_angle:
            decimate.SetFeatureAngle(feature_angle)
        decimate.SetSplitting(splitting)
        decimate.SetSplitAngle(splitting_angle)
        decimate.SetInflectionPointRatio(inflection_point_ratio)
        if vertex_degree:
            decimate.SetDegree(vertex_degree)

        decimate.SetTargetReduction(1 - fraction)
        decimate.SetInputData(poly)
        decimate.Update()
        self._update(decimate.GetOutput())

        self.pipeline = OperationNode(
            "decimate_pro",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def decimate_binned(self, divisions=(), use_clustering=False) -> Self:
        """
        Downsample the number of vertices in a mesh.

        This filter preserves the `celldata` of the input dataset,
        if `use_clustering=True` also the `pointdata` will be preserved in the result.

        Args:
            divisions (list):
                number of divisions along x, y and z axes.
            use_clustering (bool):
                use [vtkQuadricClustering](https://vtk.org/doc/nightly/html/classvtkQuadricClustering.html)
                instead of
                [vtkBinnedDecimation](https://vtk.org/doc/nightly/html/classvtkBinnedDecimation.html).

        See also: `decimate()` and `decimate_pro()`.
        """
        if use_clustering:
            decimate = vtki.new("QuadricClustering")
            decimate.CopyCellDataOn()
        else:
            decimate = vtki.new("BinnedDecimation")
            decimate.ProducePointDataOn()
            decimate.ProduceCellDataOn()

        decimate.SetInputData(self.dataset)

        if len(divisions) == 0:
            decimate.SetAutoAdjustNumberOfDivisions(1)
        else:
            decimate.SetAutoAdjustNumberOfDivisions(0)
            decimate.SetNumberOfDivisions(divisions)
        decimate.Update()

        self._update(decimate.GetOutput())
        self.metadata["decimate_binned_divisions"] = decimate.GetNumberOfDivisions()
        self.pipeline = OperationNode(
            "decimate_binned",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def generate_random_points(self, n: int, min_radius=0.0) -> Points:
        """
        Generate `n` uniformly distributed random points
        inside the polygonal mesh.

        A new point data array is added to the output points
        called "OriginalCellID" which contains the index of
        the cell ID in which the point was generated.

        Args:
            n (int):
                number of points to generate.
            min_radius (float):
                impose a minimum distance between points.
                If `min_radius` is set to 0, the points are
                generated uniformly at random inside the mesh.
                If `min_radius` is set to a positive value,
                the points are generated uniformly at random
                inside the mesh, but points closer than `min_radius`
                to any other point are discarded.

        Returns a `vedo.Points` object.

        Note:
            Consider using `points.probe(msh)` or
            `points.interpolate_data_from(msh)`
            to interpolate existing mesh data onto the new points.

        Examples:
        ```python
        from vedo import *
        msh = Mesh(dataurl + "panther.stl").lw(2)
        pts = msh.generate_random_points(20000, min_radius=0.5)
        print("Original cell ids:", pts.pointdata["OriginalCellID"])
        show(pts, msh, axes=1).close()
        ```
        """
        cmesh = self.clone().clean().triangulate().compute_cell_size()
        triangles = cmesh.cells
        vertices = cmesh.vertices
        areas = np.asarray(cmesh.celldata["Area"])
        if areas.size == 0 or triangles is None or len(triangles) == 0:
            raise ValueError(
                "generate_random_points() requires a mesh with valid triangulated cells"
            )
        cumul = np.cumsum(areas)

        out_pts = []
        orig_cell = []
        for _ in range(n):
            # choose a triangle based on area
            random_area = np.random.random() * cumul[-1]
            it = np.searchsorted(cumul, random_area)
            A, B, C = vertices[triangles[it]]
            # calculate the random point in the triangle
            r1, r2 = np.random.random(2)
            if r1 + r2 > 1:
                r1 = 1 - r1
                r2 = 1 - r2
            out_pts.append((1 - r1 - r2) * A + r1 * B + r2 * C)
            orig_cell.append(it)
        nporig_cell = np.array(orig_cell, dtype=np.uint32)

        vpts = Points(out_pts)
        vpts.pointdata["OriginalCellID"] = nporig_cell

        if min_radius > 0:
            vpts.subsample(min_radius, absolute=True)

        vpts.point_size(5).color("k1")
        vpts.name = "RandomPoints"
        vpts.pipeline = OperationNode(
            "generate_random_points", c="#edabab", parents=[self]
        )
        return vpts

    def delete_cells(self, ids: list[int]) -> Self:
        """
        Remove cells from the mesh object by their ID.
        Points (vertices) are not removed (you may use `clean()` to remove those).
        """
        self.dataset.BuildLinks()
        for cid in ids:
            self.dataset.DeleteCell(cid)
        self.dataset.RemoveDeletedCells()
        self.dataset.Modified()
        self.cell_locator = None
        self.line_locator = None
        self.mapper.Modified()
        self.pipeline = OperationNode(
            "delete_cells",
            parents=[self],
            comment=f"#cells {self.dataset.GetNumberOfCells()}",
        )
        return self

    def delete_cells_by_point_index(self, indices: list[int]) -> Self:
        """
        Delete a list of vertices identified by any of their vertex index.

        See also `delete_cells()`.

        Examples:
            - [delete_mesh_pts.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/delete_mesh_pts.py)

                ![](https://vedo.embl.es/images/basic/deleteMeshPoints.png)
        """
        cell_ids = vtki.vtkIdList()
        self.dataset.BuildLinks()
        for i in np.unique(indices):
            self.dataset.GetPointCells(i, cell_ids)
            for j in range(cell_ids.GetNumberOfIds()):
                self.dataset.DeleteCell(cell_ids.GetId(j))

        self.dataset.RemoveDeletedCells()
        self.dataset.Modified()
        self.cell_locator = None
        self.line_locator = None
        self.pipeline = OperationNode("delete_cells_by_point_index", parents=[self])
        return self

    def collapse_edges(self, distance: float, iterations=1) -> Self:
        """
        Collapse mesh edges that are shorter than `distance`.

        Examples:
            ```python
            from vedo import *
            np.random.seed(2)
            grid1 = Grid().add_gaussian_noise(0.8).triangulate().lw(1)
            grid1.celldata['scalar'] = grid1.cell_centers().coordinates[:,1]
            grid2 = grid1.clone().collapse_edges(0.1)
            show(grid1, grid2, N=2, axes=1)
            ```
        """
        for _ in range(iterations):
            medges = self.edges
            newpts = self.vertices
            moved = set()
            collapse_pairs = []
            for id0, id1 in medges:
                p0, p1 = newpts[id0], newpts[id1]
                if (
                    np.linalg.norm(p1 - p0) < distance
                    and id0 not in moved
                    and id1 not in moved
                ):
                    midpoint = (p0 + p1) / 2
                    newpts[id0] = midpoint
                    newpts[id1] = midpoint
                    moved.add(id0)
                    moved.add(id1)
                    collapse_pairs.append((id0, id1))
            self.vertices = newpts

            # interpolate point data arrays at each collapsed midpoint
            pd = self.dataset.GetPointData()
            for arr_i in range(pd.GetNumberOfArrays()):
                arr = pd.GetArray(arr_i)
                if arr is None:
                    continue
                data = vtk2numpy(arr)  # writable view into VTK buffer
                for id0, id1 in collapse_pairs:
                    data[id0] = (data[id0] + data[id1]) / 2
                arr.Modified()
            pd.Modified()

            cpd = vtki.new("CleanPolyData")
            cpd.ConvertLinesToPointsOff()
            cpd.ConvertPolysToLinesOff()
            cpd.ConvertStripsToPolysOff()
            cpd.SetInputData(self.dataset)
            cpd.Update()
            self._update(cpd.GetOutput())

        self.pipeline = OperationNode(
            "collapse_edges",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def compute_adjacency(self) -> list[set]:
        """
        Computes the adjacency list for mesh edge-graph.

        Returns:
            a list with i-th entry being the set
            of indices of vertices connected by an edge to i-th vertex
        """
        inc = [set() for _ in range(self.npoints)]
        arr = self.cells_as_flat_array
        i = 0
        n = len(arr)
        while i < n:
            nc = int(arr[i]); i += 1
            if nc >= 2:
                for j in range(nc):
                    inc[arr[i + j]].update((arr[i + (j - 1) % nc], arr[i + (j + 1) % nc]))
            i += nc
        return inc

    def find_adjacent_vertices(self, index, depth=1, adjacency_list=None) -> set:
        """
        Computes the ball of radius `n` in the mesh' edge-graph metric
        centered at vertex `index`.

        Args:
            index (int):
                index of the vertex
            depth (int):
                depth of the search in the edge-graph metric.

        Returns:
            the set of indices of the vertices which are at most `depth` edges from vertex `index`.
        """
        if adjacency_list is None:
            adjacency_list = self.compute_adjacency()
        k = self.npoints
        if not (0 <= index < k):
            raise IndexError(f"index {index} out of range [0, {k})")
        if len(adjacency_list) != k:
            raise ValueError(
                f"adjacency_list must have {k} entries, got {len(adjacency_list)}"
            )
        ball = {index}
        i = 0
        while i < depth and len(ball) < k:
            frontier = set()
            for v in ball:
                frontier |= adjacency_list[v]
            ball |= frontier
            i += 1
        return np.array(list(ball), dtype=int)

    def smooth(
        self, niter=15, pass_band=0.1, edge_angle=15, feature_angle=60, boundary=False
    ) -> Self:
        """
        Adjust mesh point positions using the so-called "Windowed Sinc" method.

        This is a low-pass filter applied to the positions of the vertices:
        fine details such as noise or the staircase steps of an isosurface are
        attenuated, while the large-scale shape is mostly preserved.
        See [vtkWindowedSincPolyDataFilter](https://vtk.org/doc/nightly/html/classvtkWindowedSincPolyDataFilter.html).

        Args:
            niter (int):
                number of iterations.
                It is the degree of the polynomial that approximates the filter,
                10 to 20 is usually enough.
            pass_band (float):
                cut-off frequency of the low-pass filter, a number between 0 and 2.
                Lower values give stronger smoothing,
                a value of 2 leaves the mesh practically unchanged.
            edge_angle (float):
                edge angle to control smoothing along edges (either interior or boundary).
            feature_angle (float):
                specifies the feature angle for sharp edge identification.
            boundary (bool):
                specify if boundary should also be smoothed or kept unmodified

        Examples:
            - [mesh_smoother1.py](https://github.com/marcomusy/vedo/tree/master/examples/advanced/mesh_smoother1.py)

            ![](https://vedo.embl.es/images/advanced/mesh_smoother2.png)
        """
        cl = vtki.new("CleanPolyData")
        cl.SetInputData(self.dataset)
        cl.Update()
        smf = vtki.new("WindowedSincPolyDataFilter")
        smf.SetInputData(cl.GetOutput())
        smf.SetNumberOfIterations(niter)
        smf.SetEdgeAngle(edge_angle)
        smf.SetFeatureAngle(feature_angle)
        smf.SetPassBand(pass_band)
        smf.NormalizeCoordinatesOn()
        smf.NonManifoldSmoothingOn()
        smf.FeatureEdgeSmoothingOn()
        smf.SetBoundarySmoothing(boundary)
        smf.Update()

        self._update(smf.GetOutput())

        self.pipeline = OperationNode(
            "smooth", parents=[self], comment=f"#pts {self.dataset.GetNumberOfPoints()}"
        )
        return self

    def fill_holes(self, size=None) -> Self:
        """
        Identifies and fills holes in the input mesh.
        Holes are identified by locating boundary edges, linking them together
        into loops, and then triangulating the resulting loops.

        Args:
            size (float):
                Approximate limit to the size of the hole that can be filled.

        Examples:
            - [fillholes.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/fillholes.py)
        """
        fh = vtki.new("FillHolesFilter")
        if not size:
            mb = self.diagonal_size()
            size = mb / 10
        fh.SetHoleSize(size)
        fh.SetInputData(self.dataset)
        fh.Update()

        self._update(fh.GetOutput())

        self.pipeline = OperationNode(
            "fill_holes",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def contains(self, point: tuple, tol=1e-05) -> bool:
        """
        Return True if point is inside a polydata closed surface.

        Note:
            if you have many points to check use `inside_points()` instead.

        Examples:
            ```python
            from vedo import *
            s = Sphere().c('green5').alpha(0.5)
            pt  = [0.1, 0.2, 0.3]
            print("Sphere contains", pt, s.contains(pt))
            show(s, Point(pt), axes=1).close()
            ```
        """
        points = vtki.vtkPoints()
        points.InsertNextPoint(point)
        poly = vtki.vtkPolyData()
        poly.SetPoints(points)
        sep = vtki.new("SelectEnclosedPoints")
        sep.SetTolerance(tol)
        sep.CheckSurfaceOff()
        sep.SetInputData(poly)
        sep.SetSurfaceData(self.dataset)
        sep.Update()
        return bool(sep.IsInside(0))

    def inside_points(
        self, pts: Points | list, invert=False, tol=1e-05, return_ids=False
    ) -> Points | np.ndarray:
        """
        Return the point cloud that is inside mesh surface as a new Points object.

        If return_ids is True a list of IDs is returned and in addition input points
        are marked by a pointdata array named "IsInside".

        Examples:
            `print(pts.pointdata["IsInside"])`

        Examples:
            - [pca_ellipsoid.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/pca_ellipsoid.py)

            ![](https://vedo.embl.es/images/basic/pca.png)
        """
        if isinstance(pts, Points):
            poly = pts.dataset
            ptsa = pts.coordinates
        else:
            ptsa = np.asarray(pts)
            vpoints = vtki.vtkPoints()
            vpoints.SetData(numpy2vtk(ptsa, dtype=np.float32))
            poly = vtki.vtkPolyData()
            poly.SetPoints(vpoints)

        sep = vtki.new("SelectEnclosedPoints")
        # sep = vtki.new("ExtractEnclosedPoints()
        sep.SetTolerance(tol)
        sep.SetInputData(poly)
        sep.SetSurfaceData(self.dataset)
        sep.SetInsideOut(invert)
        sep.Update()

        varr = sep.GetOutput().GetPointData().GetArray("SelectedPoints")
        mask = vtk2numpy(varr).astype(bool)
        ids = np.array(range(len(ptsa)), dtype=int)[mask]

        if isinstance(pts, Points):
            varr.SetName("IsInside")
            pts.dataset.GetPointData().AddArray(varr)

        if return_ids:
            return ids

        pcl = Points(ptsa[ids])
        pcl.name = "InsidePoints"

        parents = [self, pts] if isinstance(pts, Points) else [self]
        pcl.pipeline = OperationNode(
            "inside_points",
            parents=parents,
            comment=f"#pts {pcl.dataset.GetNumberOfPoints()}",
        )
        return pcl

    def boundaries(
        self,
        boundary_edges=True,
        manifold_edges=False,
        non_manifold_edges=False,
        feature_angle=None,
        return_point_ids=False,
        return_cell_ids=False,
        cell_edge=False,
    ) -> Self | np.ndarray:
        """
        Return the boundary lines of an input mesh.
        Check also `vedo.core.CommonAlgorithms.mark_boundaries()` method.

        Args:
            boundary_edges (bool):
                Turn on/off the extraction of boundary edges.
            manifold_edges (bool):
                Turn on/off the extraction of manifold edges.
            non_manifold_edges (bool):
                Turn on/off the extraction of non-manifold edges.
            feature_angle (bool):
                Specify the min angle btw 2 faces for extracting edges.
            return_point_ids (bool):
                return a numpy array of point indices
            return_cell_ids (bool):
                return a numpy array of cell indices
            cell_edge (bool):
                set to `True` if a cell need to share an edge with
                the boundary line, or `False` if a single vertex is enough

        Examples:
            - [boundaries.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/boundaries.py)

            ![](https://vedo.embl.es/images/basic/boundaries.png)
        """
        fe = vtki.new("FeatureEdges")
        fe.SetBoundaryEdges(boundary_edges)
        fe.SetNonManifoldEdges(non_manifold_edges)
        fe.SetManifoldEdges(manifold_edges)
        try:
            fe.SetPassLines(True)  # vtk9.2
        except AttributeError:
            pass
        fe.ColoringOff()
        fe.SetFeatureEdges(False)
        if feature_angle is not None:
            fe.SetFeatureEdges(True)
            fe.SetFeatureAngle(feature_angle)

        if return_point_ids or return_cell_ids:
            ids = vtki.new_ids_filter()
            if ids is None:
                vedo.logger.error(
                    "boundaries(): cannot instantiate vtkIdFilter/vtkGenerateIds"
                )
                raise RuntimeError("boundaries(): missing VTK ids filter")
            ids.SetInputData(self.dataset)
            ids.SetPointIdsArrayName("BoundaryIds")
            ids.SetPointIds(True)
            ids.Update()

            fe.SetInputData(ids.GetOutput())
            fe.Update()

            vid = fe.GetOutput().GetPointData().GetArray("BoundaryIds")
            npid = vtk2numpy(vid).astype(int)

            if return_point_ids:
                return npid

            if return_cell_ids:
                n = 1 if cell_edge else 0
                inface = []
                for i, face in enumerate(self.cells):
                    # isin = np.any([vtx in npid for vtx in face])
                    isin = 0
                    for vtx in face:
                        isin += int(vtx in npid)
                        if isin > n:
                            break
                    if isin > n:
                        inface.append(i)
                return np.array(inface).astype(int)

            return self

        else:
            fe.SetInputData(self.dataset)
            fe.Update()
            msh = Mesh(fe.GetOutput(), c="p").lw(5).lighting("off")
            msh.name = "MeshBoundaries"

            msh.pipeline = OperationNode(
                "boundaries",
                parents=[self],
                shape="octagon",
                comment=f"#pts {msh.dataset.GetNumberOfPoints()}",
            )
            return msh

    def imprint(self, loopline, tol=0.01) -> Self:
        """
        Imprint the contact surface of one object onto another surface.

        Args:
            loopline (vedo.Line):
                a Line object to be imprinted onto the mesh.
            tol (float):
                projection tolerance which controls how close the imprint
                surface must be to the target.

        Examples:
            ```python
            from vedo import *
            grid = Grid()#.triangulate()
            circle = Circle(r=0.3, res=24).pos(0.11,0.12)
            line = Line(circle, closed=True, lw=4, c='r4')
            grid.imprint(line)
            show(grid, line, axes=1).close()
            ```
            ![](https://vedo.embl.es/images/feats/imprint.png)
        """
        loop = vtki.new("ContourLoopExtraction")
        loop.SetInputData(loopline.dataset)
        loop.Update()

        clean_loop = vtki.new("CleanPolyData")
        clean_loop.SetInputData(loop.GetOutput())
        clean_loop.Update()

        imp = vtki.new("ImprintFilter")
        imp.SetTargetData(self.dataset)
        imp.SetImprintData(clean_loop.GetOutput())
        imp.SetTolerance(tol)
        imp.BoundaryEdgeInsertionOn()
        imp.TriangulateOutputOn()
        imp.Update()

        self._update(imp.GetOutput())

        self.pipeline = OperationNode(
            "imprint",
            parents=[self],
            comment=f"#pts {self.dataset.GetNumberOfPoints()}",
        )
        return self

    def connected_vertices(self, index: int) -> list[int]:
        """Find all vertices connected to an input vertex specified by its index.

        Examples:
            - [connected_vtx.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/connected_vtx.py)

            ![](https://vedo.embl.es/images/basic/connVtx.png)
        """
        poly = self.dataset
        poly.BuildLinks()

        cell_idlist = vtki.vtkIdList()
        poly.GetPointCells(index, cell_idlist)

        seen = set()
        for i in range(cell_idlist.GetNumberOfIds()):
            point_idlist = vtki.vtkIdList()
            poly.GetCellPoints(cell_idlist.GetId(i), point_idlist)
            for j in range(point_idlist.GetNumberOfIds()):
                idj = point_idlist.GetId(j)
                if idj != index:
                    seen.add(idj)

        return list(seen)

    def extract_cells(self, ids: list[int]) -> Self:
        """
        Extract a subset of cells from a mesh and return it as a new mesh.
        """
        selectCells = vtki.new("SelectionNode")
        selectCells.SetFieldType(vtki.get_class("SelectionNode").CELL)
        selectCells.SetContentType(vtki.get_class("SelectionNode").INDICES)
        idarr = vtki.vtkIdTypeArray()
        idarr.SetNumberOfComponents(1)
        idarr.SetNumberOfValues(len(ids))
        for i, v in enumerate(ids):
            idarr.SetValue(i, v)
        selectCells.SetSelectionList(idarr)

        selection = vtki.new("Selection")
        selection.AddNode(selectCells)

        extractSelection = vtki.new("ExtractSelection")
        extractSelection.SetInputData(0, self.dataset)
        extractSelection.SetInputData(1, selection)
        extractSelection.Update()

        gf = vtki.new("GeometryFilter")
        gf.SetInputData(extractSelection.GetOutput())
        gf.Update()
        msh = Mesh(gf.GetOutput())
        msh.copy_properties_from(self)
        return msh

    def connected_cells(self, index: int, return_ids=False) -> Self | list[int]:
        """Find all cells connected to an input vertex specified by its index."""
        dpoly = self.dataset
        dpoly.BuildLinks()

        idlist = vtki.vtkIdList()
        dpoly.GetPointCells(index, idlist)

        rids = [int(idlist.GetId(k)) for k in range(idlist.GetNumberOfIds())]
        if return_ids:
            return rids

        ids = vtki.vtkIdTypeArray()
        ids.SetNumberOfComponents(1)
        for cid in rids:
            ids.InsertNextValue(cid)

        selection_node = vtki.new("SelectionNode")
        selection_node.SetFieldType(vtki.get_class("SelectionNode").CELL)
        selection_node.SetContentType(vtki.get_class("SelectionNode").INDICES)
        selection_node.SetSelectionList(ids)
        selection = vtki.new("Selection")
        selection.AddNode(selection_node)
        extractSelection = vtki.new("ExtractSelection")
        extractSelection.SetInputData(0, dpoly)
        extractSelection.SetInputData(1, selection)
        extractSelection.Update()
        gf = vtki.new("GeometryFilter")
        gf.SetInputData(extractSelection.GetOutput())
        gf.Update()
        return Mesh(gf.GetOutput()).lw(1)

    def silhouette(
        self, direction=None, border_edges=True, feature_angle=False
    ) -> Self:
        """
        Return a new line `Mesh` which corresponds to the outer `silhouette`
        of the input as seen along a specified `direction`, this can also be
        a `vtkCamera` object.

        Args:
            direction (list):
                viewpoint direction vector.
                If `None` this is guessed by looking at the minimum
                of the sides of the bounding box.
            border_edges (bool):
                enable or disable generation of border edges
            feature_angle (float):
                minimal angle for sharp edges detection.
                If set to `False` the functionality is disabled.

        Examples:
            - [silhouette1.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/silhouette1.py)

            ![](https://vedo.embl.es/images/basic/silhouette1.png)
        """
        sil = vtki.new("PolyDataSilhouette")
        sil.SetInputData(self.dataset)
        sil.SetBorderEdges(border_edges)
        if feature_angle is False:
            sil.SetEnableFeatureAngle(0)
        else:
            sil.SetEnableFeatureAngle(1)
            sil.SetFeatureAngle(feature_angle)

        plt = vedo.current_plotter()
        if direction is None and plt and plt.camera:
            sil.SetCamera(plt.camera)
            m = Mesh()
            m.mapper.SetInputConnection(sil.GetOutputPort())

        elif isinstance(direction, vtki.vtkCamera):
            sil.SetCamera(direction)
            m = Mesh()
            m.mapper.SetInputConnection(sil.GetOutputPort())

        elif direction == "2d":
            sil.SetVector(3.4, 4.5, 5.6)  # random
            sil.SetDirectionToSpecifiedVector()
            sil.Update()
            m = Mesh(sil.GetOutput())

        elif is_sequence(direction):
            sil.SetVector(direction)
            sil.SetDirectionToSpecifiedVector()
            sil.Update()
            m = Mesh(sil.GetOutput())
        else:
            vedo.logger.error(
                f"in silhouette() unknown direction type {type(direction)}"
            )
            vedo.logger.error(
                "first render the scene with show() or specify camera/direction"
            )
            return self

        m.lw(2).c((0, 0, 0)).lighting("off")
        m.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        m.pipeline = OperationNode("silhouette", parents=[self])
        m.name = "Silhouette"
        return m

    def isobands(self, n=10, vmin=None, vmax=None) -> Self:
        """
        Return a new `Mesh` representing the isobands of the active scalars.
        This is a new mesh where the scalar is now associated to cell faces and
        used to colorize the mesh.

        Args:
            n (int):
                number of isobands in the range
            vmin (float):
                minimum of the range
            vmax (float):
                maximum of the range

        Examples:
            - [isolines.py](https://github.com/marcomusy/vedo/tree/master/examples/pyplot/isolines.py)
        """
        r0, r1 = self.dataset.GetScalarRange()
        if vmin is None:
            vmin = r0
        if vmax is None:
            vmax = r1

        if vmin >= vmax:
            vedo.logger.warning("isobands(): vmin >= vmax, returning empty mesh")
            return Mesh()

        dx = (vmax - vmin) / float(n)
        bands = []
        b = [vmin, vmin + dx / 2.0, vmin + dx]
        for _ in range(n):
            bands.append(b)
            b = [b[0] + dx, b[1] + dx, b[2] + dx]

        bcf = vtki.new("BandedPolyDataContourFilter")
        bcf.SetInputData(self.dataset)
        for i, band in enumerate(bands):
            bcf.SetValue(i, band[2])
        # Value mode: output cell scalars are actual data values, matching the
        # existing lut range [vmin, vmax] so coloring is correct.
        bcf.SetScalarModeToValue()
        bcf.GenerateContourEdgesOff()
        bcf.Update()
        bcf.GetOutput().GetCellData().GetScalars().SetName("IsoBands")

        m1 = Mesh(bcf.GetOutput()).compute_normals(cells=True)
        lut = self.mapper.GetLookupTable()
        m1.mapper.SetLookupTable(lut)
        m1.mapper.SetScalarRange(lut.GetRange())
        m1.mapper.SetScalarModeToUseCellData()
        m1.pipeline = OperationNode("isobands", parents=[self])
        m1.name = "IsoBands"
        return m1

    def isolines(self, n=10, vmin=None, vmax=None) -> Self:
        """
        Return a new `Mesh` representing the isolines of the active scalars.

        Args:
            n (int, list):
                number of isolines in the range, a list of specific values can also be passed.
            vmin (float):
                minimum of the range
            vmax (float):
                maximum of the range

        Examples:
            - [isolines.py](https://github.com/marcomusy/vedo/tree/master/examples/pyplot/isolines.py)

            ![](https://vedo.embl.es/images/pyplot/isolines.png)
        """
        bcf = vtki.new("ContourFilter")
        bcf.SetInputData(self.dataset)
        r0, r1 = self.dataset.GetScalarRange()
        if vmin is None:
            vmin = r0
        if vmax is None:
            vmax = r1
        if vmin > vmax:
            vedo.logger.warning("isolines(): vmin > vmax, returning empty mesh")
            return Mesh()
        if is_sequence(n):
            i = 0
            for val in n:
                if vmin <= val <= vmax:
                    bcf.SetValue(i, val)
                    i += 1
        else:
            bcf.GenerateValues(n, vmin, vmax)
        bcf.Update()
        sf = vtki.new("Stripper")
        sf.SetJoinContiguousSegments(True)
        sf.SetInputData(bcf.GetOutput())
        sf.Update()
        cl = vtki.new("CleanPolyData")
        cl.SetInputData(sf.GetOutput())
        cl.Update()
        msh = Mesh(cl.GetOutput(), c="k").lighting("off")
        msh.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        msh.pipeline = OperationNode("isolines", parents=[self])
        msh.name = "IsoLines"
        return msh

    def _extrusion_input(self):
        return self.dataset

    def extrude(
        self, zshift=1.0, direction=(), rotation=0.0, dr=0.0, cap=True, res=1
    ) -> Self:
        """
        Sweep a polygonal data creating a "skirt" from free edges and lines, and lines from vertices.
        The input dataset is swept around the z-axis to create new polygonal primitives.
        For example, sweeping a line results in a cylindrical shell, and sweeping a circle creates a torus.

        You can control whether the sweep of a 2D object (i.e., polygon or triangle strip)
        is capped with the generating geometry.
        Also, you can control the angle of rotation, and whether translation along the z-axis
        is performed along with the rotation. (Translation is useful for creating "springs").
        You also can adjust the radius of the generating geometry using the "dR" keyword.

        The skirt is generated by locating certain topological features.
        Free edges (edges of polygons or triangle strips only used by one polygon or triangle strips)
        generate surfaces. This is true also of lines or polylines. Vertices generate lines.

        This filter can be used to model axisymmetric objects like cylinders, bottles, and wine glasses;
        or translational/rotational symmetric objects like springs or corkscrews.

        Args:
            zshift (float):
                translation along the z-axis applied during the sweep (independent of `direction`).
            direction (list):
                two-component ``(dx, dy)`` shear coefficients applied to the output after rotation.
                Each unit of z in the result is sheared by ``dx`` in x and ``dy`` in y.
                Only the first two elements are used; `zshift` is unaffected by this parameter.
            rotation (float):
                set the angle of rotation.
            dr (float):
                set the radius variation in absolute units.
            cap (bool):
                enable or disable capping.
            res (int):
                set the resolution of the generating geometry.

        Warning:
            Some polygonal objects have no free edges (e.g., sphere). When swept, this will result
            in two separate surfaces if capping is on, or no surface if capping is off.

        Examples:
            - [extrude1.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/extrude1.py)

            ![](https://vedo.embl.es/images/basic/extrude.png)
        """
        rf = vtki.new("RotationalExtrusionFilter")
        rf.SetInputData(self._extrusion_input())  # must not be transformed
        rf.SetResolution(res)
        rf.SetCapping(cap)
        rf.SetAngle(rotation)
        rf.SetTranslation(zshift)
        rf.SetDeltaRadius(dr)
        rf.Update()

        m = Mesh(_orient_outwards(rf.GetOutput()) if cap else rf.GetOutput())

        if len(direction) >= 2:
            if len(direction) > 2:
                vedo.logger.warning("extrude(): direction uses only the first 2 components (dx, dy)")
            p = self.pos()
            LT = vedo.LinearTransform()
            LT.translate(-p)
            LT.concatenate([[1, 0, direction[0]], [0, 1, direction[1]], [0, 0, 1]])
            LT.translate(p)
            m.apply_transform(LT)

        m.copy_properties_from(self).flat().lighting("default")
        m.pipeline = OperationNode(
            "extrude", parents=[self], comment=f"#pts {m.dataset.GetNumberOfPoints()}"
        )
        m.name = "ExtrudedMesh"
        return m

    def extrude_linear(
        self,
        shift: float = 1.0,
        direction: Sequence[float] = (0, 0, 1),
        cap: bool = True,
        use_normal: bool = False,
    ) -> Self:
        """
        Linearly extrude polygonal data using ``vtkLinearExtrusionFilter``.

        Args:
            shift (float):
                Extrusion scale factor. The total displacement of each point is
                ``shift * direction``, so pass a unit vector in `direction` unless
                intentional scaling via its magnitude is desired.
            direction (list):
                Extrusion vector. Ignored when ``use_normal=True``.
                Should normally be a unit vector; non-unit vectors scale the extrusion distance.
            cap (bool):
                Enable or disable capping.
            use_normal (bool):
                If ``True``, extrude along point normals instead of a fixed vector.

        Examples:
            - [extrude2.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/extrude2.py)
        """
        lf = vtki.new("LinearExtrusionFilter")
        lf.SetInputData(self._extrusion_input())  # must not be transformed
        lf.SetCapping(cap)
        lf.SetScaleFactor(shift)

        if use_normal:
            lf.SetExtrusionTypeToNormalExtrusion()
        else:
            lf.SetExtrusionTypeToVectorExtrusion()
            if len(direction) != 3:
                vedo.logger.error(
                    "in extrude_linear(), direction must have 3 components"
                )
                raise ValueError("direction must have 3 components")
            lf.SetVector(direction[0], direction[1], direction[2])

        lf.Update()

        m = Mesh(_orient_outwards(lf.GetOutput()) if cap else lf.GetOutput())
        m.copy_properties_from(self).flat().lighting("default")
        m.pipeline = OperationNode(
            "extrude_linear",
            parents=[self],
            comment=f"#pts {m.dataset.GetNumberOfPoints()}",
        )
        m.name = "LinearExtrudedMesh"
        return m

    def extrude_and_trim_with(
        self,
        surface: "Mesh",
        direction=(0, 0, 1),
        strategy="all",
        cap=True,
        cap_strategy="max",
    ) -> Self:
        """
        Extrude a Mesh and trim it with an input surface mesh.

        Args:
            surface (Mesh):
                the surface mesh to trim with.
            direction (list):
                3D extrusion direction vector.
            strategy (str):
                either ``"bound"`` (boundary edges only) or ``"all"`` (all edges).
            cap (bool):
                enable or disable capping.
            cap_strategy (str):
                either ``"intersect"``, ``"min"``, ``"max"``, or ``"ave"``
                (intersection, minimum, maximum, or average distance).

        The input Mesh is swept along a specified direction forming a "skirt"
        from the boundary edges 2D primitives (i.e., edges used by only one polygon);
        and/or from vertices and lines.
        The extent of the sweeping is limited by a second input: defined where
        the sweep intersects a user-specified surface.

        Capping of the extrusion can be enabled.
        In this case the input, generating primitive is copied inplace as well
        as to the end of the extrusion skirt.
        (See warnings below on what happens if the intersecting sweep does not
        intersect, or partially intersects the trim surface.)

        Note that this method operates in two fundamentally different modes
        based on the extrusion strategy.
        If the strategy is "boundary_edges", then only the boundary edges of the input's
        2D primitives are extruded (verts and lines are extruded to generate lines and quads).
        However, if the extrusions strategy is "all_edges", then every edge of the 2D primitives
        is used to sweep out a quadrilateral polygon (again verts and lines are swept to produce lines and quads).

        Warning:
            The extrusion direction is assumed to define an infinite line.
            The intersection with the trim surface is along a ray from the - to + direction,
            however only the first intersection is taken.
            Some polygonal objects have no free edges (e.g., sphere). When swept, this will result in two separate
            surfaces if capping is on and "boundary_edges" enabled,
            or no surface if capping is off and "boundary_edges" is enabled.
            If all the extrusion lines emanating from an extruding primitive do not intersect the trim surface,
            then no output for that primitive will be generated. In extreme cases, it is possible that no output
            whatsoever will be generated.

        Examples:
            ```python
            from vedo import *
            sphere = Sphere([-1,0,4]).rotate_x(25).wireframe().color('red5')
            circle = Circle([0,0,0], r=2, res=100).color('b6')
            extruded_circle = circle.extrude_and_trim_with(
                sphere,
                direction=[0,-0.2,1],
                strategy="bound",
                cap=True,
                cap_strategy="intersect",
            )
            circle.lw(3).color("tomato").shift(dz=-0.1)
            show(circle, sphere, extruded_circle, axes=1).close()
            ```
        """
        if len(direction) != 3:
            vedo.logger.error("extrude_and_trim_with(): direction must have 3 components")
            raise ValueError("direction must have 3 components")

        trimmer = vtki.new("TrimmedExtrusionFilter")
        trimmer.SetInputData(self._extrusion_input())
        trimmer.SetCapping(cap)
        trimmer.SetExtrusionDirection(direction)
        trimmer.SetTrimSurfaceData(surface.dataset)
        if "bound" in strategy:
            trimmer.SetExtrusionStrategyToBoundaryEdges()
        elif "all" in strategy:
            trimmer.SetExtrusionStrategyToAllEdges()
        else:
            vedo.logger.warning(f"extrude_and_trim_with(): unknown strategy {strategy!r}")

        if "intersect" in cap_strategy:
            trimmer.SetCappingStrategyToIntersection()
        elif "min" in cap_strategy:
            trimmer.SetCappingStrategyToMinimumDistance()
        elif "max" in cap_strategy:
            trimmer.SetCappingStrategyToMaximumDistance()
        elif "ave" in cap_strategy:
            trimmer.SetCappingStrategyToAverageDistance()
        else:
            vedo.logger.warning(
                f"extrude_and_trim_with(): unknown cap_strategy {cap_strategy!r}"
            )

        trimmer.Update()

        m = Mesh(_orient_outwards(trimmer.GetOutput()) if cap else trimmer.GetOutput())
        m.copy_properties_from(self).flat().lighting("default")
        m.pipeline = OperationNode(
            "extrude_and_trim",
            parents=[self, surface],
            comment=f"#pts {m.dataset.GetNumberOfPoints()}",
        )
        m.name = "ExtrudedAndTrimmedMesh"
        return m

    def split(
        self, max_regions=1000, flag=False, must_share_edge=False, sort_by_area=True
    ) -> list[Self]:
        """
        Split a mesh by connectivity and return the pieces as a list.

        Args:
            max_regions (int):
                maximum number of mesh parts to return.
            flag (bool):
                if True, return a list containing only `self` updated in-place
                with a "RegionId" array added (on point data normally, on cell
                data when `must_share_edge=True`) instead of splitting into
                separate meshes.
            must_share_edge (bool):
                if True, regions that share only a single point (not a full
                edge) are treated as separate.
            sort_by_area (bool):
                if True, sort the returned pieces by decreasing area.
                Pipeline nodes are only recorded for the first 10 pieces.

        Examples:
            - [splitmesh.py](https://github.com/marcomusy/vedo/tree/master/examples/advanced/splitmesh.py)

            ![](https://vedo.embl.es/images/advanced/splitmesh.png)
        """
        pd = self.dataset
        if must_share_edge:
            if pd.GetNumberOfPolys() == 0:
                vedo.logger.warning("in split(): no polygons found. Skip.")
                return [self]
            cf = vtki.new("PolyDataEdgeConnectivityFilter")
            cf.BarrierEdgesOff()
        else:
            cf = vtki.new("PolyDataConnectivityFilter")

        cf.SetInputData(pd)
        cf.SetExtractionModeToAllRegions()
        cf.SetColorRegions(True)
        cf.Update()
        out = cf.GetOutput()

        if not out.GetNumberOfPoints():
            return [self]

        if flag:
            self._update(out)
            self.pipeline = OperationNode("split mesh", parents=[self])
            return [self]

        tagged = Mesh(out)
        if must_share_edge:
            arr = tagged.celldata["RegionId"]
            on = "cells"
        else:
            arr = tagged.pointdata["RegionId"]
            on = "points"

        if len(arr) == 0:
            return [self]

        n_regions = min(int(arr.max()) + 1, max_regions)

        pieces = []
        for t in range(n_regions):
            piece = Mesh(out).threshold("RegionId", t, t, on=on)
            piece.name = f"MeshRegion{t}"
            pieces.append((piece, piece.area() if sort_by_area else 0))

        if sort_by_area:
            pieces.sort(key=lambda x: x[1], reverse=True)

        result = []
        for i, (piece, _) in enumerate(pieces):
            piece.color(i + 1)
            piece.mapper.ScalarVisibilityOff()
            if i < 10:
                piece.pipeline = OperationNode(
                    f"split mesh {i}",
                    parents=[self],
                    comment=f"#pts {piece.dataset.GetNumberOfPoints()}",
                )
            result.append(piece)
        return result

    def extract_largest_region(self) -> Self:
        """
        Extract the largest connected part of a mesh and discard all the smaller pieces.

        Examples:
            - [largestregion.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/largestregion.py)
        """
        conn = vtki.new("PolyDataConnectivityFilter")
        conn.SetExtractionModeToLargestRegion()
        conn.ScalarConnectivityOff()
        conn.SetInputData(self.dataset)
        conn.Update()

        m = Mesh(conn.GetOutput())
        m.copy_properties_from(self)
        m.pipeline = OperationNode(
            "extract_largest_region",
            parents=[self],
            comment=f"#pts {m.dataset.GetNumberOfPoints()}",
        )
        m.name = "MeshLargestRegion"
        return m

    def boolean(self, operation: str, mesh2, method=0, tol=None) -> Self:
        """Volumetric union, intersection and subtraction of surfaces.

        Use `operation` for the allowed operations `['plus', 'intersect', 'minus']`.

        Two possible algorithms are available.
        Setting `method` to 0 (the default) uses the boolean operation algorithm
        written by Cory Quammen, Chris Weigle, and Russ Taylor (https://doi.org/10.54294/216g01);
        setting `method` to 1 will use the "loop" boolean algorithm
        written by Adam Updegrove (https://doi.org/10.1016/j.advengsoft.2016.01.015).

        Use `tol` to specify the absolute tolerance used to determine
        when the distance between two points is considered to be zero (defaults to 1e-6).

        Examples:
            - [boolean.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/boolean.py)

            ![](https://vedo.embl.es/images/basic/boolean.png)
        """
        if method == 0:
            bf = vtki.new("BooleanOperationPolyDataFilter")
        elif method == 1:
            bf = vtki.new("LoopBooleanPolyDataFilter")
        else:
            raise ValueError(f"Unknown method={method}")

        poly1 = self.clone().compute_normals().dataset
        poly2 = mesh2.clone().compute_normals().dataset

        if operation.lower() in ("plus", "+"):
            bf.SetOperationToUnion()
        elif operation.lower() == "intersect":
            bf.SetOperationToIntersection()
        elif operation.lower() in ("minus", "-"):
            bf.SetOperationToDifference()

        if tol:
            bf.SetTolerance(tol)

        bf.SetInputData(0, poly1)
        bf.SetInputData(1, poly2)
        bf.Update()

        msh = Mesh(bf.GetOutput(), c=None)
        msh.flat()

        msh.pipeline = OperationNode(
            "boolean " + operation,
            parents=[self, mesh2],
            shape="cylinder",
            comment=f"#pts {msh.dataset.GetNumberOfPoints()}",
        )
        msh.name = self.name + operation + mesh2.name
        return msh

    @staticmethod
    def _triangles_and_faces(data) -> tuple[vtki.vtkPolyData, np.ndarray]:
        """Cut the faces into triangles, and tell which face each triangle comes from."""
        n = data.GetNumberOfCells()
        if not data.GetNumberOfPolys() and not data.GetNumberOfStrips():
            return data, np.arange(n)
        poly = vtki.vtkPolyData()  # with the faces only, cells of other types come first
        poly.SetPoints(data.GetPoints())
        poly.SetPolys(data.GetPolys())
        poly.SetStrips(data.GetStrips())
        poly.GetFieldData().ShallowCopy(data.GetFieldData())
        ids = np.arange(n - poly.GetNumberOfCells(), n)
        poly.GetCellData().AddArray(numpy2vtk(ids, name="faces"))
        triangles = vtki.new("TriangleFilter")
        triangles.SetInputData(poly)
        triangles.Update()
        poly = triangles.GetOutput()
        return poly, vtk2numpy(poly.GetCellData().GetArray("faces"))

    def intersect_with(self, mesh2, tol=1e-06) -> Self:
        """
        Intersect this Mesh with the input surface to return a set of lines.

        Examples:
            - [surf_intersect.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/surf_intersect.py)

                ![](https://vedo.embl.es/images/basic/surfIntersect.png)
        """
        bf = vtki.new("IntersectionPolyDataFilter")
        bf.SetGlobalWarningDisplay(0)
        bf.SetTolerance(tol)
        # Only the lines are needed: also cutting up the two meshes may never end.
        bf.SplitFirstOutputOff()
        bf.SplitSecondOutputOff()
        # this filter skips all polygons that are not triangles
        poly1, faces1 = self._triangles_and_faces(self.dataset)
        poly2, faces2 = self._triangles_and_faces(mesh2.dataset)
        bf.SetInputData(0, poly1)
        bf.SetInputData(1, poly2)
        bf.Update()
        msh = Mesh(bf.GetOutput(), c="k", alpha=1).lighting("off")
        for name, faces in (("Input0CellID", faces1), ("Input1CellID", faces2)):
            ids = msh.celldata[name]
            if ids is not None:
                # VTK can return invalid ids for faces that lie on faces of the other mesh
                valid = (ids >= 0) & (ids < len(faces))
                # in place: setting an array also colors the lines by it
                ids[valid] = faces[ids[valid]]
                ids[~valid] = -1
        msh.properties.SetLineWidth(3)
        msh.pipeline = OperationNode(
            "intersect_with", parents=[self, mesh2], comment=f"#pts {msh.npoints}"
        )
        msh.name = "SurfaceIntersection"
        return msh

    def intersect_with_line(
        self, p0, p1=None, return_ids=False, tol=0, all_hits=False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Return the list of points intersecting the mesh
        along the segment defined by two points `p0` and `p1`.

        `p0` can also be a `Points` object with exactly 2 points,
        in which case `p1` is ignored.

        Use `return_ids` to return the cell ids along with point coords.
        Set `all_hits=True` to return distinct intersections in order from
        `p0` to `p1`, including successive crossings in the same direction
        (e.g. a stack of open surfaces). Coincident hits at a shared edge
        or vertex return one point and one incident cell id.

        Pass `tol` to set the intersection tolerance.
        With `tol=0`, the default mode uses 1/10000 of the segment length
        and `all_hits=True` uses zero tolerance. A positive tolerance can
        admit near misses along edges with `vtkStaticCellLocator`, used for
        `all_hits=True` and on VTK 9.7.0–9.7.1.

        Examples:
            ```python
            from vedo import *
            s = Spring()
            pts = s.intersect_with_line([0,0,0], [1,0.1,0])
            ln = Line([0,0,0], [1,0.1,0], c='blue')
            ps = Points(pts, r=10, c='r')
            show(s, ln, ps, bg='white').close()
            ```
            ![](https://user-images.githubusercontent.com/32848391/55967065-eee08300-5c79-11e9-8933-265e1bab9f7e.png)
        """
        if isinstance(p0, Points):
            coords = p0.coordinates
            if len(coords) != 2:
                raise ValueError(
                    f"intersect_with_line: Points object must have exactly 2 points, got {len(coords)}"
                )
            p0, p1 = coords[0], coords[1]

        if not self.ncells:  # vtkOBBTree would crash
            pts = np.zeros((0, 3))
            return (pts, np.zeros(0, dtype=np.uint32)) if return_ids else pts

        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)

        if not tol and not all_hits:
            tol = mag(p1 - p0) / 10000

        explicit_tol = vedo.vtk_version >= (9, 7, 0)
        # These releases index cell-local coordinates with global point ids in
        # vtkOBBTree (VTK fix 023cea962593eb3501f94afeb61f519c22f6fe90).
        use_fallback = (9, 7, 0) <= vedo.vtk_version <= (9, 7, 1)
        use_cell_locator = all_hits or use_fallback
        vpts = vtki.vtkPoints()
        idlist = vtki.vtkIdList()
        if use_cell_locator:
            vpts.SetDataTypeToDouble()
            self._ensure_cell_locator().IntersectWithLine(p0, p1, tol, vpts, idlist)
        else:
            if not self.line_locator or (
                not explicit_tol and self.line_locator.GetTolerance() != tol
            ):
                self.line_locator = vtki.new("OBBTree")
                self.line_locator.SetDataSet(self.dataset)
                if not explicit_tol:
                    self.line_locator.SetTolerance(tol)
                self.line_locator.BuildLocator()

            if explicit_tol:
                self.line_locator.IntersectWithLine(p0, p1, tol, vpts, idlist)
            else:
                self.line_locator.IntersectWithLine(p0, p1, vpts, idlist)

        n = vpts.GetNumberOfPoints()
        pts2 = np.zeros((n, 3))
        for i in range(n):
            vpts.GetPoint(i, pts2[i])

        if use_cell_locator and n > 1:
            def classify_hit(index):
                """Return VTK's inside (1), outside (0) or error (-1) code."""
                face = self.dataset.GetCell(idlist.GetId(index))
                return face.EvaluatePosition(
                    pts2[index], [0.0] * 3, vtki.mutable(0), [0.0] * 3,
                    vtki.mutable(0.0), [0.0] * face.GetNumberOfPoints(),
                )

            # Cell locators report each incident cell at shared edges/vertices.
            # Use roundoff, not tol, to distinguish crossings of thin surfaces.
            # Default mode also requires alternating entry and exit as in OBBTree.
            scale = max(mag(p1 - p0), np.max(np.abs(pts2)))
            epsilon = 8 * np.finfo(float).eps * scale
            keep = []
            last, last_sense = None, 0
            polygon = vtki.get_class("Polygon")

            def crossing_sense(cell):
                normal = [0.0, 0.0, 0.0]
                if cell.IsA("vtkTriangleStrip"):
                    # A strip's point order is not a polygon boundary. Use the
                    # triangle hit by the line, including its alternating winding.
                    sub_id = vtki.mutable(0)
                    cell.IntersectWithLine(
                        p0, p1, tol, vtki.mutable(0.0), [0.0] * 3, [0.0] * 3, sub_id,
                    )
                    j = int(sub_id)
                    a = np.array(cell.GetPoints().GetPoint(j))
                    b = np.array(cell.GetPoints().GetPoint(j + 1 + (j % 2)))
                    c = np.array(cell.GetPoints().GetPoint(j + 2 - (j % 2)))
                    normal = np.cross(b - a, c - a)
                else:
                    polygon.ComputeNormal(cell.GetPoints(), normal)
                return np.sign(np.dot(normal, p1 - p0))

            for i in range(n):
                cell = self.dataset.GetCell(idlist.GetId(i))
                sense = 0 if all_hits else crossing_sense(cell)
                if last is not None and (
                    (sense and sense == last_sense)
                    or mag(pts2[i] - pts2[last]) <= epsilon
                ):
                    # Prefer a hit inside the face to a near miss on a neighbor.
                    last_id = idlist.GetId(keep[-1])
                    adjacent = any(
                        self.dataset.IsPointUsedByCell(cell.GetPointId(j), last_id)
                        for j in range(cell.GetNumberOfPoints())
                    )
                    if adjacent and classify_hit(keep[-1]) == 0 and classify_hit(i) == 1:
                        keep[-1] = i
                    continue
                # Keep the original crossing order even if we replace its face.
                last, last_sense = i, sense
                if not keep or mag(pts2[i] - pts2[keep[-1]]) > epsilon:
                    keep.append(i)
            pts2 = pts2[keep]

        if return_ids:
            pts_ids = np.array(
                [idlist.GetId(i) for i in range(idlist.GetNumberOfIds())],
                dtype=np.uint32,
            )
            if use_cell_locator and n > 1:
                pts_ids = pts_ids[keep]
            return (pts2, pts_ids)

        return pts2

    def intersect_with_plane(self, origin=(0, 0, 0), normal=(1, 0, 0)) -> Self:
        """
        Intersect this Mesh with a plane to return a set of lines.

        Examples:
            ```python
            from vedo import *
            sph = Sphere()
            mi = sph.clone().intersect_with_plane().join()
            print(mi.lines)
            show(sph, mi, axes=1).close()
            ```
            ![](https://vedo.embl.es/images/feats/intersect_plane.png)
        """
        plane = vtki.new("Plane")
        plane.SetOrigin(origin)
        plane.SetNormal(normal)

        cutter = vtki.new("PolyDataPlaneCutter")
        cutter.SetInputData(self.dataset)
        cutter.SetPlane(plane)
        cutter.InterpolateAttributesOn()
        cutter.ComputeNormalsOff()
        cutter.Update()

        msh = Mesh(cutter.GetOutput())
        msh.c("k").lw(3).lighting("off")
        msh.pipeline = OperationNode(
            "intersect_with_plane",
            parents=[self],
            comment=f"#pts {msh.dataset.GetNumberOfPoints()}",
        )
        msh.name = "PlaneIntersection"
        return msh

    def cut_closed_surface(
        self, origins, normals, invert=False, return_assembly=False
    ) -> Self | vedo.Assembly:
        """
        Cut/clip a closed surface mesh with a collection of planes.
        This will produce a new closed surface by creating new polygonal
        faces where the input surface hits the planes.

        The orientation of the polygons that form the surface is important.
        Polygons have a front face and a back face, and it's the back face that defines
        the interior or "solid" region of the closed surface.
        When a plane cuts through a "solid" region, a new cut face is generated,
        but not when a clipping plane cuts through a hole or "empty" region.
        This distinction is crucial when dealing with complex surfaces.
        Note that if a simple surface has its back faces pointing outwards,
        then that surface defines a hole in a potentially infinite solid.

        Non-manifold surfaces should not be used with this method.

        By default the part of the surface on the back side (negative normal side)
        of each plane is kept. Pass `invert=True` to keep the front side instead.
        Note this convention is opposite to `cut_with_planes()`.

        Args:
            origins (list):
                list of plane origins
            normals (list):
                list of plane normals, pointing toward the region to be removed
            invert (bool):
                if True, keep the front (positive normal) side instead.
            return_assembly (bool):
                return the cap and the clipped surfaces as a `vedo.Assembly`.

        Examples:
            ```python
            from vedo import *
            s = Sphere(res=50).linewidth(1)
            origins = [[-0.7, 0, 0], [0, -0.6, 0]]
            normals = [[-1, 0, 0], [0, -1, 0]]
            s.cut_closed_surface(origins, normals)
            show(s, axes=1).close()
            ```
        """
        if len(origins) != len(normals):
            vedo.logger.error("cut_closed_surface: origins and normals must have the same length")
            return self

        planes = vtki.new("PlaneCollection")
        for p, n in zip(origins, normals):
            plane = vtki.vtkPlane()
            plane.SetOrigin(vedo.utils.make3d(p))
            plane.SetNormal(vedo.utils.make3d(n))
            planes.AddItem(plane)
        clipper = vtki.new("ClipClosedSurface")
        clipper.SetInputData(self.dataset)
        clipper.SetClippingPlanes(planes)
        clipper.PassPointDataOn()
        clipper.GenerateFacesOn()
        clipper.SetScalarModeToNone()
        clipper.SetInsideOut(not invert)

        if return_assembly:
            clipper.GenerateClipFaceOutputOn()
            clipper.Update()
            parts = []
            for i in range(clipper.GetNumberOfOutputPorts()):
                msh = Mesh(clipper.GetOutput(i))
                msh.copy_properties_from(self)
                msh.name = "CutClosedSurface"
                msh.pipeline = OperationNode(
                    "cut_closed_surface",
                    parents=[self],
                    comment=f"#pts {msh.dataset.GetNumberOfPoints()}",
                )
                parts.append(msh)
            asse = vedo.Assembly(parts)
            asse.name = "CutClosedSurface"
            return asse

        else:
            clipper.GenerateClipFaceOutputOff()
            clipper.Update()
            self._update(clipper.GetOutput())
            self.name = "CutClosedSurface"
            self.pipeline = OperationNode(
                "cut_closed_surface",
                parents=[self],
                comment=f"#pts {self.dataset.GetNumberOfPoints()}",
            )
            return self

    def collide_with(self, mesh2, tol=0, return_bool=False) -> Self | bool:
        """
        Collide this Mesh with the input surface.
        Information is stored in `ContactCells1` and `ContactCells2`.
        """
        ipdf = vtki.new("CollisionDetectionFilter")

        transform0 = vtki.vtkTransform()
        transform1 = vtki.vtkTransform()

        ipdf.SetCellTolerance(tol)
        # this filter only looks at the first three points of a polygon
        poly1, faces1 = self._triangles_and_faces(self.dataset)
        poly2, faces2 = self._triangles_and_faces(mesh2.dataset)
        ipdf.SetInputData(0, poly1)
        ipdf.SetInputData(1, poly2)
        ipdf.SetTransform(0, transform0)
        ipdf.SetTransform(1, transform1)
        if return_bool:
            ipdf.SetCollisionModeToFirstContact()
        else:
            ipdf.SetCollisionModeToAllContacts()
        ipdf.Update()

        if return_bool:
            return bool(ipdf.GetNumberOfContacts())

        msh = Mesh(ipdf.GetContactsOutput(), "k", 1).lighting("off")
        msh.metadata["ContactCells1"] = faces1[
            vtk2numpy(ipdf.GetOutput(0).GetFieldData().GetArray("ContactCells"))
        ]
        msh.metadata["ContactCells2"] = faces2[
            vtk2numpy(ipdf.GetOutput(1).GetFieldData().GetArray("ContactCells"))
        ]
        msh.properties.SetLineWidth(3)

        msh.pipeline = OperationNode(
            "collide_with",
            parents=[self, mesh2],
            comment=f"#pts {msh.dataset.GetNumberOfPoints()}",
        )
        msh.name = "SurfaceCollision"
        return msh

    def geodesic(self, start, end) -> Self:
        """
        Dijkstra algorithm to compute the geodesic line.
        Takes as input a polygonal mesh and performs a single source shortest path calculation.

        The output mesh contains the array "VertexIDs" that contains the ordered list of vertices
        traversed to get from the start vertex to the end vertex.

        Args:
            start (int, list):
                start vertex index or close point `[x,y,z]`
            end (int, list):
                end vertex index or close point `[x,y,z]`

        Examples:
            - [geodesic_curve.py](https://github.com/marcomusy/vedo/tree/master/examples/advanced/geodesic_curve.py)

                ![](https://vedo.embl.es/images/advanced/geodesic.png)
        """
        if is_sequence(start):
            cc = self.coordinates
            pa = Points(cc)
            start = pa.closest_point(start, return_point_id=True)
            end = pa.closest_point(end, return_point_id=True)

        # vtkDijkstra only follows the edges of triangles, lines and polygons
        # with 5 or more vertices: quads and strips must be triangulated
        triangles = vtki.new("TriangleFilter")
        triangles.SetInputData(self.dataset)
        triangles.Update()

        dijkstra = vtki.new("DijkstraGraphGeodesicPath")
        dijkstra.SetInputData(triangles.GetOutput())
        dijkstra.SetStartVertex(end)  # inverted in vtk
        dijkstra.SetEndVertex(start)
        dijkstra.Update()

        weights = vtki.vtkDoubleArray()
        dijkstra.GetCumulativeWeights(weights)

        idlist = dijkstra.GetIdList()
        ids = [idlist.GetId(i) for i in range(idlist.GetNumberOfIds())]

        length = weights.GetMaxId() + 1
        arr = np.zeros(length)
        for i in range(length):
            arr[i] = weights.GetTuple(i)[0]

        poly = dijkstra.GetOutput()

        vdata = numpy2vtk(arr)
        vdata.SetName("CumulativeWeights")
        poly.GetPointData().AddArray(vdata)

        vdata2 = numpy2vtk(ids, dtype=np.uint)
        vdata2.SetName("VertexIDs")
        poly.GetPointData().AddArray(vdata2)
        poly.GetPointData().Modified()

        dmesh = Mesh(poly).copy_properties_from(self)
        dmesh.lw(3).alpha(1).lighting("off")
        dmesh.name = "GeodesicLine"

        dmesh.pipeline = OperationNode(
            "GeodesicLine",
            parents=[self],
            comment=f"#steps {poly.GetNumberOfPoints()}",
        )
        return dmesh

    #####################################################################
    ### Stuff returning a Volume object
    #####################################################################
    def binarize(
        self,
        values=(255, 0),
        spacing=None,
        dims=None,
        origin=None,
    ) -> vedo.Volume:
        """
        Convert a `Mesh` into a `Volume` where
        the interior voxels value is set to `values[0]` (255 by default), while
        the exterior voxels value is set to `values[1]` (0 by default).

        Args:
            values (list):
                background and foreground values.
            spacing (list):
                voxel spacing in x, y and z.
            dims (list):
                dimensions (nr. of voxels) of the output volume.
            origin (list):
                position in space of the (0,0,0) voxel.

        Examples:
            - [mesh2volume.py](https://github.com/marcomusy/vedo/tree/master/examples/volumetric/mesh2volume.py)

                ![](https://vedo.embl.es/images/volumetric/mesh2volume.png)
        """
        if len(values) != 2:
            raise ValueError("values must be a list of 2 values")
        fg_value, bg_value = values

        bounds = self.bounds()
        if spacing is None:  # compute spacing
            spacing = [0, 0, 0]
            diagonal = np.sqrt(
                (bounds[1] - bounds[0]) ** 2
                + (bounds[3] - bounds[2]) ** 2
                + (bounds[5] - bounds[4]) ** 2
            )
            spacing[0] = spacing[1] = spacing[2] = diagonal / 250.0

        if dims is None:  # compute dimensions
            dim = [0, 0, 0]
            for i in [0, 1, 2]:
                dim[i] = int(np.ceil((bounds[i * 2 + 1] - bounds[i * 2]) / spacing[i]))
        else:
            dim = dims

        white_img = vtki.vtkImageData()
        white_img.SetDimensions(dim)
        white_img.SetSpacing(spacing)
        white_img.SetExtent(0, dim[0] - 1, 0, dim[1] - 1, 0, dim[2] - 1)

        if origin is None:
            origin = [0, 0, 0]
            origin[0] = bounds[0] + spacing[0]
            origin[1] = bounds[2] + spacing[1]
            origin[2] = bounds[4] + spacing[2]
        white_img.SetOrigin(origin)

        # if direction_matrix is not None:
        #     white_img.SetDirectionMatrix(direction_matrix)

        white_img.AllocateScalars(vtki.VTK_UNSIGNED_CHAR, 1)

        # fill the image with foreground voxels:
        white_img.GetPointData().GetScalars().Fill(fg_value)

        # polygonal data --> image stencil:
        pol2stenc = vtki.new("PolyDataToImageStencil")
        pol2stenc.SetInputData(self.dataset)
        pol2stenc.SetOutputOrigin(white_img.GetOrigin())
        pol2stenc.SetOutputSpacing(white_img.GetSpacing())
        pol2stenc.SetOutputWholeExtent(white_img.GetExtent())
        pol2stenc.Update()

        # cut the corresponding white image and set the background:
        imgstenc = vtki.new("ImageStencil")
        imgstenc.SetInputData(white_img)
        imgstenc.SetStencilConnection(pol2stenc.GetOutputPort())
        # imgstenc.SetReverseStencil(True)
        imgstenc.SetBackgroundValue(bg_value)
        imgstenc.Update()

        vol = vedo.Volume(imgstenc.GetOutput())
        vol.name = "BinarizedVolume"
        vol.pipeline = OperationNode(
            "binarize",
            parents=[self],
            comment=f"dims={tuple(vol.dimensions())}",
            c="#e9c46a:#0096c7",
        )
        return vol

    def signed_distance(
        self, bounds=None, dims=(20, 20, 20), invert=False, max_radius=None
    ) -> vedo.Volume:
        """
        Compute the `Volume` object whose voxels contains
        the signed distance from the mesh.

        Args:
            bounds (list):
                bounds of the output volume
            dims (list):
                dimensions (nr. of voxels) of the output volume
            invert (bool):
                flip the sign
            max_radius (float):
                ignored for meshes (only valid for point clouds); kept for API uniformity

        Examples:
            - [volume_from_mesh.py](https://github.com/marcomusy/vedo/tree/master/examples/volumetric/volume_from_mesh.py)
        """
        if max_radius is not None:
            vedo.logger.warning(
                "signed_distance(): max_radius is ignored for meshes (only valid for point clouds)."
            )
        if bounds is None:
            bounds = self.bounds()

        imp = vtki.new("ImplicitPolyDataDistance")
        imp.SetInput(self.dataset)

        sample = vtki.new("SampleFunction")
        sample.SetImplicitFunction(imp)
        sample.SetModelBounds(bounds)
        sample.SetSampleDimensions(dims)
        sample.SetOutputScalarTypeToFloat()
        sample.SetScalarArrayName("Scalars")
        sample.Update()
        img = sample.GetOutput()

        if invert:
            mat = vtki.new("ImageMathematics")
            mat.SetInput1Data(img)
            mat.SetOperationToMultiplyByK()
            mat.SetConstantK(-1)
            mat.Update()
            img = mat.GetOutput()

        vol = vedo.Volume(img)
        vol.name = "SignedVolume"

        vol.pipeline = OperationNode(
            "signed_distance",
            parents=[self],
            comment=f"dims={tuple(vol.dimensions())}",
            c="#e9c46a:#0096c7",
        )
        return vol

    def tetralize(
        self,
        side=0.02,
        nmax=300_000,
        gap=None,
        subsample=False,
        uniform=True,
        seed=0,
        debug=False,
    ) -> vedo.TetMesh:
        """
        Tetralize a closed polygonal mesh. Return a `TetMesh`.

        Args:
            side (float):
                desired side of the single tetras as fraction of the bounding box diagonal.
                Typical values are in the range (0.01 - 0.03)
            nmax (int):
                maximum random numbers to be sampled in the bounding box
            gap (float):
                keep this minimum distance from the surface,
                if None an automatic choice is made.
            subsample (bool):
                subsample input surface, the geometry might be affected
                (the number of original faces reduced), but higher tet quality might be obtained.
            uniform (bool):
                generate tets more uniformly packed in the interior of the mesh
            seed (int):
                random number generator seed
            debug (bool):
                show an intermediate plot with sampled points

        Examples:
            - [tetralize_surface.py](https://github.com/marcomusy/vedo/tree/master/examples/volumetric/tetralize_surface.py)

                ![](https://vedo.embl.es/images/volumetric/tetralize_surface.jpg)
        """
        surf = self.clone().clean().compute_normals()
        d = surf.diagonal_size()
        rng = np.random.default_rng(seed)
        if gap is None:
            gap = side * d * np.sqrt(2 / 3)
        n = int(min((1 / side) ** 3, nmax))

        # fill the space w/ points
        x0, x1, y0, y1, z0, z1 = surf.bounds()

        if uniform:
            pts = vedo.utils.pack_spheres([x0, x1, y0, y1, z0, z1], side * d * 1.42)
            if len(pts) > nmax:
                rng.shuffle(pts)
                pts = pts[:nmax]
            pts += (
                rng.normal(size=(len(pts), 3)) * side * d * 1.42 / 100
            )  # some small jitter
        else:
            disp = np.array([x0 + x1, y0 + y1, z0 + z1]) / 2
            pts = (rng.random((n, 3)) - 0.5) * np.array(
                [x1 - x0, y1 - y0, z1 - z0]
            ) + disp

        normals = surf.celldata["Normals"]
        cc = surf.cell_centers().coordinates
        subpts = cc - normals * gap * 1.05
        pts = pts.tolist() + subpts.tolist()

        if debug:
            print(".. tetralize(): subsampling and cleaning")

        fillpts = surf.inside_points(pts)
        fillpts.subsample(side)

        if gap > 0:
            fillpts.distance_to(surf)
            fillpts.threshold("Distance", above=gap)

        surf_closed = surf.clone() if subsample else surf
        if subsample:
            surf.subsample(side)

        merged_fs = vedo.merge(fillpts, surf)
        tmesh = merged_fs.generate_delaunay3d()
        tcenters = tmesh.cell_centers().coordinates

        ids = surf_closed.inside_points(tcenters, return_ids=True)
        ins = np.zeros(tmesh.ncells)
        ins[ids] = 1

        if debug:
            edges = self.edges
            points = self.coordinates
            elen = mag(points[edges][:, 0, :] - points[edges][:, 1, :])
            histo = vedo.pyplot.histogram(
                elen, xtitle="edge length", xlim=(0, 3 * side * d)
            )
            print(".. edges min, max", elen.min(), elen.max())
            fillpts.cmap("bone")
            vedo.show(
                [
                    [
                        f"This is a debug plot.\n\nGenerated points: {n}\ngap: {gap}",
                        surf.wireframe().alpha(0.2),
                        vedo.addons.Axes(surf),
                        fillpts,
                        Points(subpts).c("r4").ps(3),
                    ],
                    [
                        f"Edges mean length: {np.mean(elen)}\n\nPress q to continue",
                        histo,
                    ],
                ],
                N=2,
                sharecam=False,
                new=True,
            ).close()
            print(".. thresholding")

        tmesh.celldata["inside"] = ins.astype(np.uint8)
        tmesh.threshold("inside", above=0.9)
        tmesh.celldata.remove("inside")

        if debug:
            print(f".. tetralize() completed, ntets = {tmesh.ncells}")

        tmesh.pipeline = OperationNode(
            "tetralize",
            parents=[self],
            comment=f"#tets = {tmesh.ncells}",
            c="#e9c46a:#9e2a2b",
        )
        return tmesh
