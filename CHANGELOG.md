# Changelog

All notable changes to the project will be documented in this file.

===================================================================================
# Development Version

## Changes and Fixes

- Add `Mesh.intersect_with_line(..., all_hits=True)` to find all crossings of merged
  open surfaces facing the same direction. Hits at a shared edge or vertex count once
  (issue #875).
- Fix `utils.is_ragged()` to detect mixed scalars and sequences in either order.
  With `deep=True`, it now compares lengths at every depth across all branches (PR #1390).
- `find_cells_in_bounds()` now returns sorted IDs of cells that intersect the query box.
  Previously, cells could be included when only their bounding boxes overlapped the query box.
- Fix `cmap()` to sample both colormap endpoints and interpolate opacity across the actual palette.
- Fix `Line.curvature()`, which was 0 for lines in a plane perpendicular to the xy plane.
- All faces returned by `extrude()`, `extrude_linear()`, `extrude_and_trim_with()` and `Text3D(depth=...)`
  now point outwards. One cap, and with `extrude()` also the sides, pointed inwards, so `volume()` was wrong.
- Fix `Line.find_index_at_position()` returning a wrong index after `closest_point(return_cell_id=True)`
  or a `find_cells_*()` method, and those methods returning wrong cells after it.
- `find_cell()`, `closest_point()`, `intersect_with_line()` and the `find_cells_*()` methods no longer
  search the old dataset after `threshold()`, `crop()`, `triangulate()` or `compute_connections()`.
- `build_lut()` now keeps colors and opacity together when sorting scalar positions.
  Discrete positions act as inclusive upper limits, including for uneven intervals (issue #1025).
  Limits that cannot be separated in 65,536 bins raise `ValueError`.
- Fix the directions returned by `NonLinearTransform.compute_main_axes()`.
- `fit_line()` and `fit_plane()` no longer need memory for an N x N matrix to fit N points.
- `A * B` returns a new `LinearTransform`. Previously it also changed `A`.
- Fix `pyplot.whisker()` crashing on integer data.
- `compute_acoplanarity()`, `smooth_mls_1d()` and `smooth_mls_2d()` no longer give NaN for some points
  on a perfectly flat or straight neighborhood.
- `RoundedLine` no longer sets the z-coordinates of the array passed as input to zero.
- Fix `LinearTransform.reorient()` ignoring `rotation` when `initaxis` and `newaxis` are the same.
- Fix `compute_hessian()` for parameters at a boundary, where the diagonal was wrong by orders of magnitude
  and the off-diagonal terms were halved.
- Fix loading of binary `.pcd` files, the default of Open3D, which crashed with a `UnicodeDecodeError`.
  The coordinates are now found by field name instead of always reading the first three columns.
- Fix loading of `.off` files with vertex colors or normals (all vertices were dropped) or face colors
  (read as extra vertex indices). Comments after the data and counts on the header line are also accepted.
- `Volume("file.vtk")` and `vedo --convert file.vtk --to vti` (or `tif`, `mhd`) now read legacy
  VTK structured points, including volumes saved by `volume.write("file.vtk")` (PR #1398).
- Fix `Volume.threshold()` with equal `above` and `below`, which left the volume unchanged.
- Fix `align_to(invert=True)`, which moved the object away from the target instead of onto it.
- Fix `Volume.operation("*", 0)`, which left the volume unchanged.
- Fix the logical `Volume.operation()` (`and`, `or`, `xor`, `nand`, `nor`) on volumes with different bounds:
  the common grid stopped short of the upper bounds.
- Fix `closest_point()` returning the origin after `find_cells_along_line()`, `find_cells_along_plane()`
  finding nothing, and `find_cells_in_bounds()` finding too many cells after `closest_point()`.
- Fix `Image.add_line()` ending at the wrong point on images that are taller than wide, stray colored pixels
  drawn by `add_line()`, `add_rectangle()` and `add_triangle()`, and their crash on grayscale and RGBA images.
- Fix `Mesh.geodesic()` returning an empty line on meshes made of quads, such as `Grid()`.
- Fix `intersect_with()` ending Python or running forever on some pairs of meshes (issue #696).
- Fix `intersect_with()` returning no lines and `collide_with()` missing contacts on faces that are
  not triangles, such as those of `Cube()`. Lines in a mesh that also has faces no longer end Python
  in `collide_with()`.
- Fix `crop()` of a `Volume` or `Image` after an earlier `crop()` or `pad()`: it kept the wrong region.
- `Mesh.volume()` and `Mesh.area()` now count quads, polygons and triangle strips,
  which were silently skipped (issue #1171).
- Fix `Image.crop(pixels=True)` with only some of the margins, and `Image.warp(transform=...)`,
  which now also accepts a `LinearTransform`. Both crashed.
- Fix `Volume.slab()` after `crop()` or `pad()`: it combined the wrong slices or crashed.
  `slab_bounding_box` now matches the bounds of the volume.
- Fix `utils.triangle_solver()` returning impossible triangles with a negative or zero side
  when given two sides and the angle opposite to one of them.
- Fix `cut_with_box()` dropping the faces lying on the box and cutting off the corners of the box (issue #920).
- Fix `utils.closest()` returning the distances to all the points instead of to the closest ones,
  unless `use_tree` was set.
- Fix `project_on_plane()` ignoring the intercept `point` for the cartesian planes `"x"`, `"y"` and `"z"`.
- Fix `reconstruct_surface()` returning an empty mesh for points lying in an x, y or z plane (issue #953).
- Fix `densify()` adding a spurious point at the origin at each iteration, plus further points
  between the origin and the cloud when `niter` > 1 (issue #1114).
- Fix `Image.invert()`, which also flipped grayscale images upside down and inverted the opacity of RGBA images,
  `binarize()` counting the opacity as brightness, and `enhance()` returning a white image for bright images.
- Fix `intersect_with_line()` on an empty mesh, which ended Python with a segmentation fault.
- Fix `reorient()` on `Assembly` and `Image`: it rotated around the wrong axis, and any
  later `pos()`, `shift()`, `rotate_*()` or `scale()` discarded the new orientation.
- `rotate_x()`, `rotate_y()` and `rotate_z()` of `Assembly` and `Image` accept `rad` and `around`,
  like those of the meshes (issue #707).
- `Plotter.show()` added the global axes to the last created plotter instead of
  the one being shown, so an earlier plotter lost its axes (issue #1201).
- Fix `intersect_with_line()` missing hits or crashing after `delete_cells()` or
  `delete_cells_by_point_index()`, which kept the search trees of the old cells.
- Buttons were also pressed by the picks made for hover legends and mouse callbacks,
  so moving the mouse over a button pressed it and one click pressed it several times (issues #995 and #1034).
- Fix `subdivide(method=0)` returning an empty mesh when some points are not used by any cell,
  for example after `delete_cells()` (see issue #813).
- `make_bands()` returned an empty array when all input values are equal
  (or the input has a single element) instead of one value per input.
- `transform_point()` and `move()` of a single point in `LinearTransform` and
  `NonLinearTransform` no longer round the result to single precision.
- Fix `join_segments()` returning only a part of open lines, and of outlines that touch themselves
  in a point (issue #1238).
- `Line.reverse()`, and so `Line.mirror()`, moved the points but not their point data, leaving
  scalars and colors on the wrong points.
- Preserve viewport layout, cameras, and object placement in NumPy scene round trips.
- `Torus()` is now a closed surface, without repeated points and overlapping triangles along the seam.
  The faces of `Torus(quads=True)` point outwards (issue #710).
- Fix `DashedLine` and `plot(x, y, "--")` drawing nothing, or only some parts, when the points
  are closer to each other than the length of a dash.
- Fix `Spline(easing="InCubic")`, which squared the parameter (same as `InQuad`) instead of cubing it.
- Fix `Arc` ignoring `c` and `alpha`, and returning a wrong `length()` and `eval()` because `alpha` was stored in `is_closed`. The default color is now `k3`, as declared in the signature (issue #1339).
- Fix `Animation.play()` showing and recording an empty scene: the objects were never added
  to the renderer (issue #498).
- Fix viewport-specific clearing and finalize offscreen render windows on close.
- Fix the number shown by `add_scale_indicator()` for any `length` and before the first mouse event,
  and its position in windows with several renderers (issue #260).
- `add_scale_indicator()` now preserves label proportions when resizing a viewport
  and resumes updating when a collapsed viewport is restored.
- Apply `settings.use_parallel_projection` to every renderer, including independent
  cameras with `sharecam=False`. See `examples/basic/scale_indicator.py`.
- Fix `minbin` in `print_histogram()` and `CornerHistogram()` so the remaining bins retain their correct positions and counts.
- Fix `align_with_landmarks(least_squares=True)`, which crashed when the landmarks were given as lists.
- Fix `show(viewup=...)` with a vector along the y axis, which put the camera on the focal point,
  so nothing was visible (issue #151).
- Fix `Histogram1D(density=True)` for non-uniform `bins` and for `weights`: each bin is now divided by its own width and by the total weight, as `numpy.histogram(density=True)` does when all entries lie inside the range (issue #1340).
- Fix `Line.sweep()` of a closed line, which left out the surface between its last and first point.
- Fix `compute_clustering()` giving the labels to the wrong points, unless the points of each cluster
  were next to each other in the list (issue #1075).
- `clone()` of a `Volume`, `RectilinearGrid`, `StructuredGrid` or `ExplicitStructuredGrid` shared the data
  arrays with the original, so editing the clone's voxels or point data changed both.
- `TetMesh`, `UnstructuredGrid`, `StructuredGrid`, `RectilinearGrid`, `Assembly`, `LinearTransform`,
  `NonLinearTransform` and `texture()` accept `pathlib.Path` file names (issue #1169).
- Return a nonzero CLI status when conversion fails, and support BYU and VTS output.
- Fix `pie_chart()` raising `IndexError` when given a single fraction.
- `cut_with_point_loop()` left its helper array `Selection` as the active point scalars,
  so the mesh was drawn with the wrong colors (issue #890).
- Fix `cut_with_line()` returning the mesh uncut, and do not modify the input list.
- The pivot of `follow_camera()` now moves with the object (issue #1037).
- Return "inf"/"-inf" from `utils.precision` for infinite values instead of raising `OverflowError`, e.g. when printing a mesh with an `inf` in a point-data array.
- Validate NumPy mesh coordinates and polygon/line connectivity before VTK
  reconstruction, including legacy inputs and nested scene assemblies. Reject
  malformed cell counts and invalid vertex indices with a clear CLI message.
- Fix `pointcolors[i] = color` being drawn only the first time (issue #908).
- Ignore NaN when auto-ranging `color_map` on an array, so one NaN no longer turns every color black.
- `Video(backend="ffmpeg")` writes mp4, m4v, mov and mkv files with the pixel format `yuv420p`,
  because Firefox for example does not play `yuv444p` (see issue #210).
- `utils.get_uv()` raised `LinAlgError` for faces smaller than ~1e-3 lying in a coordinate plane;
  it now uses the 2x2 minor with the largest determinant instead of an absolute threshold.
- `LegendBox` accepts `(label, color)` pairs as entries (issue #829).
- Fix `fit_circle()` raising `ValueError` for 2D points. The center now has the dimension of the input (issue #1341).
- Fix `collide_with()` raising `IndexError` when the two meshes do not touch: `metadata` did not accept
  an empty list, and returned `None` for an empty array.
- Fix `fit_line()`, `fit_circle()`, `fit_plane()` and `fit_sphere()` returning wrong results for point
  clouds far from the origin, by computing in double precision (`fit_sphere()` also centers the data).
- Preserve per-point colors in `Tube` when consecutive points coincide, including repeated endpoints and line meshes.
- Export NumPy scenes, including the `E` shortcut, using versioned JSON metadata
  and pickle-free arrays. Newly saved `.npy`/`.npz` scenes load without enabling
  unsafe pickle compatibility; legacy scenes retain the explicit opt-in.
- Fix RGB colors of `Points` and `Mesh` in the k3d backend (issues #198 and #839).
- Disable implicit pickle loading of NumPy scenes, assemblies, and custom 3D
  fonts (security issue #1319). Trusted legacy files require the explicit
  `VEDO_ALLOW_UNSAFE_PICKLE=1` environment variable, with a warning on first use.
- Convert all bundled 3D fonts to pickle-free numeric arrays, preserving glyph
  geometry and filenames. Official downloaded fonts retain their legacy format
  for older releases and are verified against packaged SHA-256 hashes.


## Soft-breaking Changes

- Reading existing pickle-based `.npy`/`.npz` scenes and assemblies requires the
  trusted-file compatibility option above. New scene exports use the safe format;
  assembly exports still require the opt-in. Other values of the environment
  variable leave pickle disabled.
- Older vedo releases cannot read scenes saved in the new pickle-free format.


## Hard-breaking Changes



## New/Revised Examples
```
examples/animation/hessian_demo.py
examples/animation/pendulum_ode1.py
examples/animation/pendulum_ode2.py
examples/basic/scale_indicator.py
examples/extras/manifold3d_boolean.py
```




#### (Internal) Broken Examples
Examples that are not fully functional and need some fixing:
```
interpolate_scalar4.py misplaced scalarbar
markpoint.py (misplaced leader indicator)
cut_and_cap.py (incomplete capping)
tests/issues/discussion_800.py (incomplete capping of tube)
```

#### (Internal) Known issues
umap_viewer3d should be revised
trackviewer (some problems with removing a track, and z spacing)
pyplot.plot cannot plot constant line or single point
numpy2volume0.py  (volume alphas look bad)

##### (Internal) Broken exports to .npz:
Fails to export correctly to npz format
```
boolean.py
cartoony.py
mesh_lut.py
mesh_map2cell.py
texturecubes.py
meshquality.py
streamlines1.py
```








===================================================================================
# Version 2026.6.3

## Changes and Fixes
- add interactive widget wrappers for line, sphere, point and cylinder placement
- add Three.js scene export support
- add quaternion utilities, Gaussian cube loading, and explicit structured-grid methods
- improve CLI: Rich logging, better `--search`, `--convert`, `--eog`, and `--run` behaviour
- fix trame backend state collisions across multiple notebook views
- fix k3d backend: cell-to-point color mapping no longer mutates the original mesh
- fix `NonLinearTransform.compute_main_axes`: Jacobian now correct at any pivot, not just the origin
- fix `LinearTransform.reorient`: antiparallel case now picks a proper perpendicular axis
- fix `grid_corners`: wrong box positions for non-square grids when `yflip=True`
- fix `color_map`: degenerate `vmax==vmin` scalar path returned wrong value
- fix `Minimizer`: convergence check, `eval()` argument type, and repeated `minimize()` calls
- fix `cart2cyl`: use `np.hypot` to avoid overflow on large inputs
- fix `write()`: pipeline was attached to discarded return value instead of the object
- migrate documentation to MkDocs; refresh examples
- improve `Settings.__str__` to show live values grouped by category;
  `"key" in settings` now works; `dry_run_mode` visible in `print(settings)`


## Soft-breaking Changes
- examples under `examples/other/` were moved to `examples/extras/`
- `settings.init_colab()` and `Settings.start_xvfb()` are now module-level functions;
  use `vedo.init_colab()` and `vedo.start_xvfb()` instead


## Hard-breaking Changes
- None


## New/Revised Examples
```
examples/extras/export_threejs.py
examples/extras/quaternion.py
examples/extras/chemistry2.py
examples/animation/aizawa_attractor.py
examples/volumetric/slicer_set_volume.py
examples/volumetric/streamlines2_linewidget.py
examples/volumetric/streamlines2_spherewidget.py
examples/volumetric/streamlines2_pointwidget.py
examples/volumetric/streamlines2_cylinderwidget.py
```

===================================================================================
# Version 2026.6.1

## Changes and Fixes
- added example with embedding matplotlib figures in a scene
- add `Line.eval2d()` useful for plotting
- improvements to the `addons.BaseCutter` as per #1263 by @natabma
- add `applications.MorphByLandmarkPlotter` class
- add `applications.MorphBySplinesPlotter` class
- fix memory leaks in Text2D and Assembly classes #1269 by @shBLOCK
- add `volume.extract_components()`
- add `applications.ImageEditor` Plotter-derived class 
- add `pointcloud.project_point_on_variety()` function
- objects can now be removed also by substring e.g. `plt.remove("*_mesh")` will remove "some_mesh"


## Soft-breaking Changes
- small changes to the API of the `addons.BaseCutter` class
- `CornerAnnotation` class removed (substituted by Text2D)
- changes in `Button` class (check examples/basic/buttons2.py)



## Hard-breaking Changes
- None


===================================================================================
# Version 2025.5.4

## Changes and Fixes
- general code cleanup with pylint.
- add `utils.compute_hessian()`
- fix issue #1224 for cells coloring in jupyter notebook for k3d
- add support for STEP files format (needs opencascade lib) #1222
- fix nan case in scalarbar3d()
- add `.rename()` method to set any object name.
- fix bug #1230 in `line.find_index_at_position()` by @natabma
- Add lazy initialization for normals (#1231) by @CorpsSansOrganes
- add chemistry module to represent molecules and proteins
- fix to Box class by @dbotwinick


## Soft-breaking Changes
Changes that may break existing code whose fixing is trivial:


## Hard-breaking Changes
Changes that will break existing code and need active thinking and some work to adapt

- None

## New/Revised Examples
```
examples/pyplot/plot_fxy0.py
examples/volumetric/image_editor.py
examples/extras/pysr_regression.py
examples/extras/chemistry1.py
tests/issues/issue_1230.py
```


===================================================================================
# Version 2024.5.3

## Changes and Fixes

- add `settings.force_single_precision_points = False` in #1137 by @JeffreyWardman and @sean-d-zydex
- fix Volume masking in #1146 by @ivishalanand 
- fix `LegendBox` in #1153 by @GerritFischer
- add `mesh.laplacian_diffusion()`
- fix `DistanceTool` in #1158
- fix `shapes.Plane.normal` in #1159 by @smoothumut
- add `Arrow.top_point()` and `Arrow.base_point()` to extract current arrow position #1163 @smoothumut
- fix `Arrow.top_index` to produce the correct index value
- add `assembly.Group.objects` by @smoothumut
- add `addons.DrawingWidget` class for tracing on planar props
- add `Video(..., scale=1)` keyword in #1168 by @YongcaiHuang
- modify `legosurface(boundary=True)` default in #1166
- make load functions compatible with pathlib #1176 by @Louis-Pujol
- fixed broken link to example #1175 by @jo-mueller
- add documentation to `Mesh.boolean()` #1173 by @jkunimune
- raise an error when calling cell_normals before compute_normals() #1172 by @jkunimune
- add documentation warning as computing normals can affect appearence of the mesh #1174 by @jkunimune
- add documentation about `Cube` and `Box` having duplicated vertices to allow defining normals #1171
- add documentation do address the behaviour of `mesh.volume()` and `mesh.is_closed()` wrt duplicated vertices.
- add `plotter.reset_clipping_range()` to reset the camera clipping range based on the bounds of the visible actors #1170
- fix issue with find_cell() in #1095
- improvements to `volume.isosurface_discrete()` in #1180 by @snownontrace
- fix bug on video frame by resetting camera clipping range in #1180 by @snownontrace
- changes in the scalarbar2d object.
- fix purging of nan in pyplot.plot()
- fix line trace to skip first point
- adjust volume transfer function for transparency @Poisoned
- fixing axes type 10 by @Poisoned
- improvements to input/output functionality for Assembly @ttsesm
- added `mesh.remove_all_lines()` method
- added keyword `Plane(edge_direction=...)` by @smoothumut
- added `isolines(..., n=list())` option to pass specific values.
- in `file_io.screenshot()` add fourth channel representing trasparency @miek0tube
- remove obsolete class `CellCenters` which is now function `object.cell_centers()`


## Soft-breaking Changes
Changes that may break existing code whose fixing is trivial:

- change `object.points()` to `object.points` everywhere.
- change `object.cell_centers` to `object.cell_centers().points` everywhere.
- change `Picture()` to `Image()` everywhere.

## Hard-breaking Changes
Changes that will break existing code and need active thinking and some work to adapt

- None


## New/Revised Examples
```
examples/advanced/spline_draw2.py
examples/volumetric/isosurfaces2.py
examples/pyplot/fit_curve2.py

tests/issues/issue_1146.py
tests/issues/discussion_1190.py
tests/issues/test_sph_harm2.py
tests/issues/issue_1218.py

tests/snippets/test_interactive_plotxy1.py
tests/snippets/test_interactive_plotxy2.py
tests/snippets/test_elastic_pendulum.py
```


===================================================================================
# Version 2024.5.2

## Changes and Fixes
- add `magic-class` example
- fix bug in `IsosurfaceBrowser` in #1064
- add `mesh.adjacency_list()` and `graph_ball()` methods by @sergei9838
- add `utils.circle_from_3points()` function.
- add example `examples/extras/iminuit2.py`
- add `rotation=..` to `Arrow2D()` class
- improvements to `applications.MorphPlotter` class
- add `FlyOverSurface` class and  `examples/basic/interaction_modes3.py`
- add `mesh.extrude_and_trim_with()` method out of #1077
- fix reset clipping range in thumbnail generation in #1085
- add `mesh.euler_characteristic()`, `mesh.genus()` and `mesh.to_reeb_graph()` in #1084
- fix `reset_camera()` by @sergei9838 and Eric
- fix handle empty axis for rotation #1113 by @JeffreyWardman 
- fix minor bug in RoundedLine #1104 by @PinkMushroom
- fix avoid overwriting screenshots with "S" key #1100 by @j042
- add support for `meshlib` in https://doc.meshinspector.com/index.html
- add relevant keyword options to `core.probe()` method
- increase precision in writing obj files in #1119 by @ManuGraiph
- add `plotter.freeze()` to freeze interaction of current renderer in #1122 by @sergei9838
- add class `addons.ButtonWidget` to address issue #1138
- add typing annotations in submodules

* allow for dictionary input in Group and Assembly by @JeffreyWardman in https://github.com/marcomusy/vedo/pull/1057
* allow assembly to correctly index objects by @JeffreyWardman in https://github.com/marcomusy/vedo/pull/1062
* backwards compatibility in typing with python < 3.11 by @JeffreyWardman in https://github.com/marcomusy/vedo/pull/1093
* avoid overwriting screenshots with `"S"` key by @j042 in https://github.com/marcomusy/vedo/pull/1100
* minor bug in RoundedLine by @PinkMushroom in https://github.com/marcomusy/vedo/pull/1104
* bugfix: add tolerance to contains by @JeffreyWardman in https://github.com/marcomusy/vedo/pull/1105
* Mitigate issue #769: don't set backend to '2d' in IPython REPLs by @paulbrodersen in https://github.com/marcomusy/vedo/pull/1108
* handle empty axis for rotation by @JeffreyWardman in https://github.com/marcomusy/vedo/pull/1113
* Print position parameter as 'pos' by @adamltyson in https://github.com/marcomusy/vedo/pull/1134

## Soft-breaking Changes
Changes that will break existing code whose fixing is trivial:

- remove `concatenate=True` keyword from `apply_transform()` discussed in  #1111


## Hard-breaking Changes
Changes that will break existing code and need active thinking and work to adapt

- None


## New/Revised Examples
```
examples/basic/interaction_modes3.py
examples/basic/interaction_modes4.py
examples/basic/buttons3.py
examples/advanced/warp4b.py
examples/extras/magic-class1.py
examples/extras/iminuit2.py
examples/extras/meshlib1.py
tests/issues/issue_1077.py
```


===================================================================================
# Version 2024.5.1

## Changes and Fixes

- fixes to `extrude()` method thanks to @JeffreyWardman
- add `utils.madcad2vedo` conversion as per #976 by @JeffreyWardman
- add `utils.camera_to_dict()`
- add `Axes(title_backface_color=...)` keyword
- fix `labels()` and `labels2d()`
- add `shapes.plot_scalar()` plot a scalar along a line.
- add support for `tetgenpy`
- add `transformations.compute_main_axes()`
- add `transformations.__call__()` to apply a transformation
- fix small bug in `pointcloud.distance_to()`
- add `applications.MorphPlotter()` to morph a polygonal mesh to a target mesh
- add `smooth_data()` to smooth/diffuse data attributes
- add `shapes.Tubes()`
- add `utils.Minimizer()` class
- add `CellCenters(Points)` class
- add `core.apply_transform_from_actor()`
- add `add volume.slab()`
- add `mesh.generate_random_points()` to generate random points onto a surface
- add `tetmesh.generate_random_points()` to generate random points in a tet mesh
- rename `integrate_arrays_over_domain()` to `integrate_data`
- extend `volume.operation()` to support logic operations as per #1002
- add `pointcloud.relax_point_positions()` method
- add `pointcloud.auto_distance()` method calculates the distance to the closest point in the same cloud of points.
- fixed `mesh.collapse_edges()` after #992
- add `mesh.cut_closed_surface()`
- fix `image.clone()` in #1011
- add `transformations.TransformInterpolator` class
- add `Line.find_index_at_position()` finds the index of the line vertex that is closest to a point
- add `visual.LightKit` class which provides "natural" lighting from 4 sources.
- add `fast-simplification` example by @Louis-Pujol in #992
- add metadata "shape" to `volume.slice_plane()` in #1018
- fix `core.mark_boundaries()` method
- add callbacks for cutters in #1020 and `examples/volumetric/slice_plane3.py`
- add `utils.andrews_curves()` function.
- add `transformations.LinearTransform.transpose()` method.
- add `pointcloud.generate_segments()` to generate a continous line from un-ordered points in 3d
- fix `assembly.__add__()` by @j042 in #1036
- small fix to `Ruler3D` class.
- add `plotter.render_hidden_lines()` method
- add slot for triangle strips in constructor `Mesh([verts, faces, lines, strips])` in #1019
- internally use "import vedo.vtkclasses as vtki" instead of "vtk" to avoid confusion
- add `join_with_strips()` in #1043
- improvements to `shapes.Ellipsoid()` and bug fixes in #978 by @daniel-a-diaz
- improvements to `pointcloud.pca_ellipsoid()` and bug fixes
- improvements to `pointcloud.pca_ellipse()` and bug fixes
- fix Plotter `a` toggle keypress
- fix viz on jupyter notebook as per #994
- fix `mesh.imprint()`
- small fix to `applications.Slicer2DPlotter`
- automatically apply the actor transform to an object actor that was moved manually (via eg "InteractorStyleTrackballActor") in #1045 and #1046 by @sergei9838
- add support to  `RectilinearGrid` and `StructuredGrid` data (experimental).
- improvements to `RayCastPlotter`
- add `visual.scalar_range()` to control mesh coloring.
- fix `shapes.Text3D.text()` by @gioda
- add `volume.isosurface_discrete()` method


## Soft Breaking Changes
Changes that can break existing code whose fixing is trivial:

- change `clone2d(scale=...)` to `clone2d(size=...)`
- remove `shapes.StreamLines(object)` becomes `object.compute_streamlines()`
- split `mesh.decimate()` into `mesh.decimate()`, `mesh.decimate_pro()` and `mesh.decimate_binned()` as per #992
- modified `core.clean()` after #992
- remove `import_window()` for obj files and create `load_obj()` by @zhouzq-thu in #891
- add `smooth_mls_12d(..., n=0)` to fix the number of neighbors in the smoothing
- modified API for `mesh.binarize()`
- `plotter.add_hover_legend()` now returns the id of the callback.
- removed `settings.render_lines_as_tubes` and `settings.hidden_line_removal`, add `plotter.render_hidden_lines()` method
- fix `close()`, `close_window()` is now obsolete and removed.


## Hard Breaking Changes
Changes that will break existing code and need active thinking and work to adapt

- None


## New/Revised Examples
```
examples/basic/sliders_hsv.py
examples/basic/buttons1.py
examples/basic/buttons2.py
examples/basic/input_box.py

examples/advanced/warp4b.py
examples/advanced/diffuse_data.py
examples/advanced/moving_least_squares1D.py

examples/volumetric/slab_vol.py
examples/volumetric/streamlines1.py
examples/volumetric/streamlines2.py
examples/volumetric/streamlines3.py
examples/volumetric/streamlines4.py
examples/volumetric/office.py
examples/volumetric/slice_plane1.py
examples/volumetric/slice_plane3.py
examples/volumetric/mesh2volume.py
examples/volumetric/read_volume3.py
examples/volumetric/rectl_grid1.py
examples/volumetric/struc_grid1.py
examples/volumetric/app_raycaster.py
examples/volumetric/isosurfaces1.py
examples/volumetric/isosurfaces2.py

examples/animation/mag_field1.py
examples/pyplot/andrews_cluster.py

examples/extras/madcad1.py
examples/extras/tetgen1.py
examples/extras/nelder-mead.py
examples/extras/fast_simpl.py

tests/issues/issue_968.py
tests/issues/issue_1025.py
tests/issues/test_force_anim.py
tests/snippets/test_discourse_1956.py
tests/snippets/test_ellipsoid_main_axes.py
tests/snippets/test_compare_fit1.py
```


===================================================================================
# Version 2023.5.0

## Main changes
Major internal refactoring.

## Breaking changes

- rename internal list `plt.actors` which now become `plt.objects`
- rename `.points()` to property `.vertices`. Hence:
    `mesh.points() -> mesh.vertices`
    `mesh.points(newpoints) -> mesh.vertices = newpoints`
- rename `.cell_centers()` to property `.cell_centers`
- rename `.faces()` to property `.cells`
- rename `.lines()` to property `.lines`
- rename `.edges()` to property `.edges`
- rename `.normals()` and split it into property `.vertex_normals` and property `.cell_normals`
- rename `picture.Picture2D(...)` which becomes `Image(...).clone2d()` (see `examples/pyplot/embed_matplotlib.py`).
- rename `Volume.probe_points()` which becomes `points.probe(volume)`
- rename `Volume.probe_line()` which becomes `line.probe(volume)`
- rename `Volume.probe_plane()` which becomes `plane.probe(volume)`
- rename `file_io.load_transform()`. `LinearTransform("file.mat")` substitutes it.
- rename `transform_with_landmarks()` to `align_with_landmarks()`
- rename `find_cells_in()` to `find_cells_in_bounds()`
- rename `mesh.is_inside(pt)` moved to `mesh.contains(pt)`
- rename `Slicer2DPlotter` moved to `application module.Slicer2DPlotter`
- rename and moved method `voronoi()` to `points.generate_voronoi()`
- rename class `Ruler` to `Ruler3D`

## Other changes
- improvements in how vtk classes are imported (allow lazy import)
- improvements to method `mesh.clone2d()`
- improvements in `Slicer3DPlotter` thanks to @daniel-a-diaz in #925
- improvements in `applications.Browser`
- add new `vedo.transformations.py` module.
- add `plotter.pick_area()` thanks to @ZiguoAtGitHub and @RubendeBruin feedback.
- add texture to npz files thanks to @zhouzq-thu in #918
- add background radial gradients
- add `utils.line_line_distance()` function
- add `utils.segment_segment_distance()` function
- add `plotter.initialize_interactor()` method
- add object hinting by hovering mouse (see `flag_labels1.py`)
- add `colors.lut_color_at(value)` the color of the lookup table at value.
- add `.show(..., screenshot="myfile.png")` keyword
- add `object.coordinates` same as `object.vertices`
- add `move()` to move single points or objects
- add `copy()` as alias to `clone()`
- add "Roll" to camera dictionary (thanks @baba-yaga )
- add `applications.Slicer3DTwinPlotter` thanks to @daniel-a-diaz
- add radii feature to `smooth_mls_2d()` by @jo-mueller (now store results in arrays `mesh.pointdata['MLSVariance']` and `mesh.pointdata['MLSValidPoint']`)
- passing a `vtkCamera` to `show(camera=...)` triggers a copy of the input which is therefore not muted by any subsequent interaction (thanks @baba-yaga )

## Bug Fixes
- bug fix in `closest_point()` thanks to @goncalo-pt
- bug fix in tformat thanks to @JohnsWor in #913
- bug fix in windows OS in timers callbacks thanks to @jonaslindemann
- bug fix to non linear tranforms mode. Now it can be instantiated with a dictionary
- bug fix in meshlab interface thanks to @JeffreyWardman in #924
- bug fix changed `mp = matplotlib.colormaps[name]` in colors.py


## New/Revised Examples
```
examples/basic/buttons.py
examples/basic/input_box.py
examples/basic/sliders2.py
examples/basic/spline_tool.py
examples/basic/interaction_modes2.py
examples/advanced/timer_callback1.py
examples/advanced/timer_callback2.py
examples/advanced/warp4a.py
examples/advanced/warp4b.py
examples/pyplot/embed_matplotlib.py
examples/pyplot/plot_fxy2.py
examples/animation/springs_fem.py
examples/animation/lorenz.py
examples/volumetric/numpy2volume0.py
examples/volumetric/slicer1.py
examples/volumetric/tet_astyle.py
examples/volumetric/tet_cut1.py
examples/volumetric/tet_cut2.py
examples/extras/flag_labels1.py
```


===================================================================================
# Version 2023.4.5

## Main changes

- Rename module `io.py` to `file_io.py` to avoid overriding stlib `io`.
- Complete revision of cutter widgets functionality
- Integration in napari thanks to @jo-mueller


### Breaking changes
- method `plotter.add()` no more accepts keyword `render=True/False`. Please use `plotter.add().render()` explicitly. Same thing for `plotter.remove()`.

### Other fixes and improvements
- added gpu acceleration for CLI volumetric visualization in #832 by @zhang-qiang-github
- fixes for `k3d` jupyter backend
- added `plotter.fov(value)` (field of view, the so called "fish-eye" effect)
- fix `ploter.get_meshes()`
- fix for `plotter.remove(unpack_assemblies=False)` method
- fix for `io.import_window()` method
- added `cut_with_cookiecutter()` to cut 2D contours.
- fix `shapes.NormalLines()` class
- added `vedo.interactor_modes` module
- added `vedo.interactor_modes.BlenderStyle` class
- added `base.pointdata.clear()` to remove all associated data 
- added `volume.hide_voxels()` for visualization
- added `Event.timerid` attribute
- fix to `Volume.operation` by @DanKrsi
- fix links in `pyplot` examples by @androbaza
- fix `screenshot_scale` and remove it from settings.
- allow initializing `ScalarBar` with a tuple range `(min, max)`
- Update API Documentation for Changing Backend by @bhacha
- Add `application.Browser().play()` to autoplay a slider
- Add `pad()` to padding a Volume with zeros voxels (useful to `dilate()`)
- Add `ProgressBarWidget()` to show a progress bar in the rendering window
- Fix Scalarbar3D logscale and change separator symbol by @XushanLu
- Fix `vedo/interactor_modes.mouse_left_move()` by @MiticoDan
- Added `applications.AnimationPlayer` class by @mikaeltulldahl
- fix convex hull in 2D by @ManuGraiph


-------------------------
## New/Revised Examples
```
examples/basic/sliders_range.py
examples/basic/interaction_modes.py
examples/advanced/timer_callback3.py
examples/advanced/warp6.py
examples/pyplot/histo_1d_e.py
examples/extras/tensor_grid2.py
examples/animation/airplane1.py
examples/animation/lorenz.py
examples/animation/gas.py
examples/animation/aspring2_player.py
```
