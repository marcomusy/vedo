#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

######################################################################## imports
import os
import sys
import logging
from importlib.metadata import PackageNotFoundError, version as pkg_version
import numpy as np
from numpy import sin, cos, sqrt, exp, log, dot, cross  # just because handy

try:
    from rich.console import Console
    from rich.logging import RichHandler
    from rich.highlighter import NullHighlighter
except ModuleNotFoundError:
    Console = None
    RichHandler = None
    NullHighlighter = None

from vedo.lazy_imports import build_attr_map, dir_lazy, getattr_lazy

try:
    from vtkmodules.vtkCommonCore import vtkVersion
except ModuleNotFoundError:
    print("Cannot find VTK installation. Please install it with:")
    print("pip install vtk")
    sys.exit(1)

#################################################
try:
    __version__ = pkg_version("vedo")
except PackageNotFoundError:
    __version__ = (
        "2026.6.3+dev04"  # fallback version if package metadata is not available
    )

from vedo.plotter import session as _session

from vedo.settings import Settings, init_colab, start_xvfb

settings = Settings()

try:
    import platform

    sys_platform = platform.system()
except (ModuleNotFoundError, AttributeError):
    sys_platform = ""

######################################################################### GLOBALS
__author__ = "Marco Musy"
__license__ = "MIT"
__maintainer__ = "M. Musy"
__email__ = "marco.musy@gmail.com"
__website__ = "https://github.com/marcomusy/vedo"
dataurl = "https://vedo.embl.es/examples/data/"


##########################################################################
vtk_version = (
    int(vtkVersion().GetVTKMajorVersion()),
    int(vtkVersion().GetVTKMinorVersion()),
    int(vtkVersion().GetVTKBuildVersion()),
)

installdir = os.path.dirname(__file__)

plotter_instance = None
notebook_plotter = None
notebook_backend = None

## fonts
def _find_fonts_path():
    """Locate the directory holding the bundled font files.

    Search the packaged ``fonts/`` directory, the directory of the
    executable (e.g. a compiled exe), and the current working directory.
    When none of them has a ``fonts/`` subdir, fall back to ``'.'`` so
    font files placed next to the executable or in the current
    directory are still found (see issue #1234).
    """
    candidates = [
        os.path.join(installdir, "fonts"),
        os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "fonts"),
        os.path.join(os.getcwd(), "fonts"),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return "."


fonts_path = _find_fonts_path()

if fonts_path:
    # Keep a unique, sorted list while supporting both source and packaged layouts.
    fonts = sorted(
        {
            os.path.splitext(_f)[0]
            for _f in os.listdir(fonts_path)
            if _f.endswith((".ttf", ".npz"))
        }
    )
else:
    fonts = []

# pyplot module to remember last figure format
last_figure = None

_LAZY_EXPORT_MAP, _LAZY_EXPORTS = build_attr_map(
    (
        "vedo.colors",
        [
            "printc",
            "printd",
            "get_color",
            "get_color_name",
            "color_map",
            "build_palette",
            "build_lut",
        ],
    ),
    (
        "vedo.core.transformations",
        [
            "Quaternion",
            "LinearTransform",
            "NonLinearTransform",
            "TransformInterpolator",
            "spher2cart",
            "cart2spher",
            "cart2cyl",
            "cyl2cart",
            "cyl2spher",
            "spher2cyl",
            "cart2pol",
            "pol2cart",
        ],
    ),
    (
        "vedo.utils",
        [
            "OperationNode",
            "ProgressBar",
            "progressbar",
            "Minimizer",
            "compute_hessian",
            "geometry",
            "is_sequence",
            "lin_interpolate",
            "vector",
            "mag",
            "mag2",
            "versor",
            "precision",
            "round_to_digit",
            "point_in_triangle",
            "point_line_distance",
            "otsu_threshold",
            "closest",
            "grep",
            "make_bands",
            "pack_spheres",
            "humansort",
            "print_histogram",
            "print_inheritance_tree",
            "camera_from_quaternion",
            "camera_from_neuroglancer",
            "camera_from_dict",
            "camera_to_dict",
            "oriented_camera",
            "vtk2numpy",
            "numpy2vtk",
            "get_uv",
            "andrews_curves",
        ],
    ),
    (
        "vedo.core",
        ["DataArrayHelper", "CommonAlgorithms", "PointAlgorithms", "VolumeAlgorithms"],
    ),
    (
        "vedo.shapes",
        [
            "Marker",
            "Line",
            "DashedLine",
            "RoundedLine",
            "Tube",
            "Tubes",
            "ThickTube",
            "Lines",
            "Spline",
            "KSpline",
            "CSpline",
            "Bezier",
            "Brace",
            "NormalLines",
            "Ribbon",
            "Arrow",
            "Arrows",
            "Arrow2D",
            "Arrows2D",
            "FlatArrow",
            "Polygon",
            "Triangle",
            "Rectangle",
            "Disc",
            "Circle",
            "GeoCircle",
            "Arc",
            "Star",
            "Star3D",
            "Cross3D",
            "IcoSphere",
            "Sphere",
            "Spheres",
            "Earth",
            "Ellipsoid",
            "Grid",
            "TessellatedBox",
            "Plane",
            "Box",
            "Cube",
            "Spring",
            "Cylinder",
            "Cone",
            "Pyramid",
            "Torus",
            "Paraboloid",
            "Hyperboloid",
            "Text2D",
            "Text3D",
            "Latex",
            "Glyph",
            "Tensors",
            "ParametricShape",
            "ConvexHull",
            "VedoLogo",
        ],
    ),
    (
        "vedo.file_io",
        [
            "load",
            "read",
            "download",
            "gunzip",
            "loadGaussianCube",
            "loadStructuredPoints",
            "loadStructuredGrid",
            "write",
            "save",
            "export_window",
            "import_window",
            "load_gltf",
            "load_obj",
            "screenshot",
            "ask",
            "Video",
            "file_info",
            "load3DS",
            "loadOFF",
            "loadSTEP",
            "loadGeoJSON",
            "loadPVD",
            "loadNeutral",
            "loadGmesh",
            "loadPCD",
            "from_numpy",
            "loadImageData",
            "to_numpy",
        ],
    ),
    ("vedo.assembly", ["Group", "Assembly"]),
    (
        "vedo.pointcloud",
        [
            "Points",
            "Point",
            "merge",
            "fit_line",
            "fit_circle",
            "fit_plane",
            "fit_sphere",
            "pca_ellipse",
            "pca_ellipsoid",
            "project_point_on_variety",
            "procrustes_alignment",
        ],
    ),
    ("vedo.mesh", ["Mesh"]),
    ("vedo.grids.image", ["Image"]),
    ("vedo.volume", ["Volume"]),
    (
        "vedo.grids",
        [
            "UnstructuredGrid",
            "TetMesh",
            "RectilinearGrid",
            "StructuredGrid",
            "ExplicitStructuredGrid",
        ],
    ),
    (
        "vedo.addons",
        [
            "ScalarBar",
            "ScalarBar3D",
            "Slider2D",
            "Slider3D",
            "Icon",
            "LegendBox",
            "Light",
            "Axes",
            "RendererFrame",
            "Ruler2D",
            "Ruler3D",
            "RulerAxes",
            "DistanceTool",
            "LineWidget",
            "SphereWidget",
            "PointWidget",
            "CylinderWidget",
            "SplineTool",
            "DrawingWidget",
            "Goniometer",
            "Button",
            "ButtonWidget",
            "Flagpost",
            "ProgressBarWidget",
            "BoxCutter",
            "PlaneCutter",
            "SphereCutter",
        ],
    ),
    ("vedo.plotter", ["Plotter", "show", "close"]),
    (
        "vedo.visual",
        [
            "CommonVisual",
            "PointsVisual",
            "VolumeVisual",
            "MeshVisual",
            "ImageVisual",
            "Actor2D",
            "LightKit",
        ],
    ),
)

_LAZY_MODULES = {
    "vtkclasses": "vedo.vtkclasses",
    "colors": "vedo.colors",
    "utils": "vedo.utils",
    "transformations": "vedo.core.transformations",
    "core": "vedo.core",
    "shapes": "vedo.shapes",
    "file_io": "vedo.file_io",
    "assembly": "vedo.assembly",
    "pointcloud": "vedo.pointcloud",
    "mesh": "vedo.mesh",
    "grids": "vedo.grids",
    "volume": "vedo.volume",
    "addons": "vedo.addons",
    "plotter": "vedo.plotter",
    "visual": "vedo.visual",
    "applications": "vedo.applications",
    "external": "vedo.external",
    "pyplot": "vedo.pyplot",
    "backends": "vedo.backends",
}

__all__ = [
    "np",
    "sin",
    "cos",
    "sqrt",
    "exp",
    "log",
    "dot",
    "cross",
    "settings",
    "init_colab",
    "start_xvfb",
    "installdir",
    "dataurl",
    "fonts_path",
    "fonts",
    "plotter_instance",
    "notebook_plotter",
    "notebook_backend",
    "last_figure",
    "sys_platform",
    "vtk_version",
    "logger",
    "current_plotter",
    "set_current_plotter",
    "current_notebook_plotter",
    "set_current_notebook_plotter",
    "current_notebook_backend",
    "set_current_notebook_backend",
    "current_last_figure",
    "set_last_figure",
    *_LAZY_EXPORTS,
]


######################################################################### LOGGING
_VEDO_LOG_FORMAT = "[vedo.%(module)s:%(lineno)d] %(message)s"
_VEDO_LOG_FORMAT_INFO = " [vedo.%(module)s] %(message)s"


class _VedoFormatter(logging.Formatter):
    def format(self, record):
        fmt = _VEDO_LOG_FORMAT_INFO if record.levelno == logging.INFO else _VEDO_LOG_FORMAT
        return logging.Formatter(fmt).format(record)


if RichHandler is not None:
    from rich.text import Text

    class _VedoRichHandler(RichHandler):
        def get_level_text(self, record):
            level_name = record.levelname
            return Text(level_name, style=f"logging.level.{level_name.lower()}")


def _build_default_log_handler(stream=None):
    """Create the default vedo log handler."""
    log_stream = (
        stream
        if stream is not None
        else sys.stdout
        if sys.stdout is not None
        else sys.__stdout__
    )
    if log_stream is None:
        log_stream = open(os.devnull, "w")

    if RichHandler is None or Console is None:
        handler = logging.StreamHandler(log_stream)
    else:
        handler = _VedoRichHandler(
            console=Console(file=log_stream),
            show_time=False,
            show_path=False,
            markup=False,
            rich_tracebacks=True,
            highlighter=NullHighlighter(),
            keywords=[],
        )

    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_VedoFormatter())
    return handler


logger = logging.getLogger("vedo")
for _handler in list(logger.handlers):
    if getattr(_handler, "_vedo_default_handler", False):
        logger.removeHandler(_handler)

_default_log_handler = _build_default_log_handler()
_default_log_handler._vedo_default_handler = True  # type: ignore[attr-defined]
logger.addHandler(_default_log_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def current_plotter():
    """Return the active plotter instance for the current runtime session."""
    return _session.get_plotter(plotter_instance)


def set_current_plotter(plotter):
    """Set the active plotter instance for the current runtime session."""
    global plotter_instance
    plotter_instance = plotter
    _session.set_plotter(plotter)
    return plotter


def current_notebook_plotter():
    """Return the active notebook plotter object for the current runtime session."""
    return _session.get_notebook_plotter(notebook_plotter)


def set_current_notebook_plotter(plotter):
    """Set the active notebook plotter object for the current runtime session."""
    global notebook_plotter
    notebook_plotter = plotter
    _session.set_notebook_plotter(plotter)
    return plotter


def current_notebook_backend():
    """Return the active notebook backend for the current runtime session."""
    return _session.get_notebook_backend(notebook_backend)


def set_current_notebook_backend(backend):
    """Set the active notebook backend for the current runtime session."""
    global notebook_backend
    notebook_backend = backend
    _session.set_notebook_backend(backend)
    return backend


def current_last_figure():
    """Return the last pyplot figure format remembered in this runtime session."""
    return _session.get_last_figure(last_figure)


def set_last_figure(figure):
    """Set the last pyplot figure format remembered in this runtime session."""
    global last_figure
    last_figure = figure
    _session.set_last_figure(figure)
    return figure


def __getattr__(name):
    """Lazy-load public API symbols and selected modules."""
    return getattr_lazy(
        __name__,
        globals(),
        name,
        attr_map=_LAZY_EXPORT_MAP,
        module_map=_LAZY_MODULES,
    )


def __dir__():
    return dir_lazy(globals(), attr_map=_LAZY_EXPORT_MAP, module_map=_LAZY_MODULES)
