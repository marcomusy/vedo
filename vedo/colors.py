#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import math
import os
import sys
from functools import lru_cache
from time import time, ctime

import numpy as np
import vedo.vtkclasses as vtki
import vedo

__docformat__ = "google"

__doc__ = """
Colors definitions and printing methods.

![](https://vedo.embl.es/images/basic/colorcubes.png)
"""

__all__ = [
    "printc",
    "printd",
    "get_color",
    "get_color_name",
    "color_map",
    "build_palette",
    "build_lut",
]

#########################################################
matplotlib = None
_has_matplotlib = None
_named_colors = None
_colors_rgb_cache = None


def _setup_colormaps():
    """Initialize colormap backends lazily to keep import time low."""
    global matplotlib, _has_matplotlib
    if _has_matplotlib is not None:
        return

    try:
        import matplotlib as _mpl

        _ = _mpl.colormaps  # matplotlib >=3.5
        matplotlib = _mpl
        _has_matplotlib = True
    except ModuleNotFoundError:
        raise RuntimeError(
            "matplotlib is required for vedo color maps. "
            "Install it with `pip install matplotlib`."
        )
    except AttributeError:
        raise RuntimeError(
            "matplotlib >= 3.5 is required for vedo color maps. "
            "Upgrade with `pip install --upgrade matplotlib`."
        )


_printc_delay_timestamp = [0]


#########################################################
# handy global shortcuts for terminal printing
# Ex.: print(colors.red + "hello" + colors.reset)
#########################################################
red = "\x1b[1m\x1b[31;1m"
green = "\x1b[1m\x1b[32;1m"
yellow = "\x1b[1m\x1b[33;1m"
blue = "\x1b[1m\x1b[34;1m"
reset = "\x1b[0m"


#########################################################
# basic color schemes
#########################################################
colors = {
    # order kind of matters because of pyplot.plot()
    "blue9": "#a8cbfe",  # bootstrap5 colors
    "blue8": "#81b4fe",
    "blue7": "#5a9cfe",
    "blue6": "#3485fd",
    "blue5": "#0d6efd",
    "blue4": "#0b5cd5",
    "blue3": "#094bac",
    "blue2": "#073984",
    "blue1": "#05285b",
    "indigo9": "#c8a9fa",
    "indigo8": "#af83f8",
    "indigo7": "#975cf6",
    "indigo6": "#7e36f4",
    "indigo5": "#6610f2",
    "indigo4": "#560dcb",
    "indigo3": "#450ba5",
    "indigo2": "#35087e",
    "indigo1": "#250657",
    "purple9": "#cbbbe9",
    "purple8": "#b49ddf",
    "purple7": "#9d7ed5",
    "purple6": "#8660cb",
    "purple5": "#6f42c1",
    "purple4": "#5d37a2",
    "purple3": "#4b2d83",
    "purple2": "#3a2264",
    "purple1": "#281845",
    "pink9": "#f0b6d3",
    "pink8": "#ea95bf",
    "pink7": "#e374ab",
    "pink6": "#dd5498",
    "pink5": "#d63384",
    "pink4": "#b42b6f",
    "pink3": "#92235a",
    "pink2": "#6f1b45",
    "pink1": "#4d1230",
    "red9": "#f2b6bc",
    "red8": "#ed969e",
    "red7": "#e77681",
    "red6": "#e25563",
    "red5": "#dc3545",
    "red4": "#b92d3a",
    "red3": "#96242f",
    "red2": "#721c24",
    "red1": "#4f1319",
    "orange9": "#fed1aa",
    "orange8": "#febc85",
    "orange7": "#fea75f",
    "orange6": "#fd933a",
    "orange5": "#fd7e14",
    "orange4": "#d56a11",
    "orange3": "#ac560e",
    "orange2": "#84420a",
    "orange1": "#5b2d07",
    "yellow9": "#ffe9a6",
    "yellow8": "#ffdf7e",
    "yellow7": "#ffd556",
    "yellow6": "#ffcb2f",
    "yellow5": "#ffc107",
    "yellow4": "#d6a206",
    "yellow3": "#ad8305",
    "yellow2": "#856404",
    "yellow1": "#5c4503",
    "green9": "#b2dfbc",
    "green8": "#8fd19e",
    "green7": "#6dc381",
    "green6": "#4ab563",
    "green5": "#28a745",
    "green4": "#228c3a",
    "green3": "#1b722f",
    "green2": "#155724",
    "green1": "#0e3c19",
    "teal9": "#afecda",
    "teal8": "#8be3c9",
    "teal7": "#67dab8",
    "teal6": "#44d2a8",
    "teal5": "#20c997",
    "teal4": "#1ba97f",
    "teal3": "#168967",
    "teal2": "#11694f",
    "teal1": "#0c4836",
    "cyan9": "#abdee5",
    "cyan8": "#86cfda",
    "cyan7": "#61c0cf",
    "cyan6": "#3cb1c3",
    "cyan5": "#17a2b8",
    "cyan4": "#13889b",
    "cyan3": "#106e7d",
    "cyan2": "#0c5460",
    "cyan1": "#083a42",
    "gray9": "#f8f9fa",
    "gray8": "#e9edef",
    "gray7": "#dee2e6",
    "gray6": "#ced4da",
    "gray5": "#adb5bd",
    "gray4": "#6c757d",
    "gray3": "#495057",
    "gray2": "#343a40",
    "gray1": "#212529",
    "aliceblue": "#F0F8FF",  # matplotlib scheme
    "antiquewhite": "#FAEBD7",
    "aqua": "#00FFFF",
    "aquamarine": "#7FFFD4",
    "azure": "#F0FFFF",
    "beige": "#F5F5DC",
    "bisque": "#FFE4C4",
    "black": "#000000",
    "blanchedalmond": "#FFEBCD",
    "blue": "#0f00fb",
    "blueviolet": "#8A2BE2",
    "brown": "#A52A2A",
    "burlywood": "#DEB887",
    "cadetblue": "#5F9EA0",
    "chartreuse": "#7FFF00",
    "chocolate": "#D2691E",
    "coral": "#FF7F50",
    "cornflowerblue": "#6495ED",
    "cornsilk": "#FFF8DC",
    "crimson": "#DC143C",
    "cyan": "#00FFFF",
    "darkblue": "#00008B",
    "darkcyan": "#008B8B",
    "darkgoldenrod": "#B8860B",
    "darkgray": "#A9A9A9",
    "darkgreen": "#006400",
    "darkkhaki": "#BDB76B",
    "darkmagenta": "#8B008B",
    "darkolivegreen": "#556B2F",
    "darkorange": "#FF8C00",
    "darkorchid": "#9932CC",
    "darkred": "#8B0000",
    "darksalmon": "#E9967A",
    "darkseagreen": "#8FBC8F",
    "darkslateblue": "#483D8B",
    "darkslategray": "#2F4F4F",
    "darkturquoise": "#00CED1",
    "darkviolet": "#9400D3",
    "deeppink": "#FF1493",
    "deepskyblue": "#00BFFF",
    "dimgray": "#696969",
    "dodgerblue": "#1E90FF",
    "firebrick": "#B22222",
    "floralwhite": "#FFFAF0",
    "forestgreen": "#228B22",
    "fuchsia": "#FF00FF",
    "gainsboro": "#DCDCDC",
    "ghostwhite": "#F8F8FF",
    "gold": "#FFD700",
    "goldenrod": "#DAA520",
    "gray": "#808080",
    "green": "#047f10",
    "greenyellow": "#ADFF2F",
    "honeydew": "#F0FFF0",
    "hotpink": "#FF69B4",
    "indianred": "#CD5C5C",
    "indigo": "#4B0082",
    "ivory": "#FFFFF0",
    "khaki": "#F0E68C",
    "lavender": "#E6E6FA",
    "lavenderblush": "#FFF0F5",
    "lawngreen": "#7CFC00",
    "lemonchiffon": "#FFFACD",
    "lightblue": "#ADD8E6",
    "lightcoral": "#F08080",
    "lightcyan": "#E0FFFF",
    "lightgray": "#D3D3D3",
    "lightgreen": "#90EE90",
    "lightpink": "#FFB6C1",
    "lightsalmon": "#FFA07A",
    "lightseagreen": "#20B2AA",
    "lightskyblue": "#87CEFA",
    "lightsteelblue": "#B0C4DE",
    "lightyellow": "#FFFFE0",
    "lime": "#00FF00",
    "limegreen": "#32CD32",
    "linen": "#FAF0E6",
    "magenta": "#FF00FF",
    "maroon": "#800000",
    "mediumaquamarine": "#66CDAA",
    "mediumblue": "#0000CD",
    "mediumorchid": "#BA55D3",
    "mediumpurple": "#9370DB",
    "mediumseagreen": "#3CB371",
    "mediumslateblue": "#7B68EE",
    "mediumspringgreen": "#00FA9A",
    "mediumturquoise": "#48D1CC",
    "mediumvioletred": "#C71585",
    "midnightblue": "#191970",
    "mintcream": "#F5FFFA",
    "mistyrose": "#FFE4E1",
    "moccasin": "#FFE4B5",
    "navajowhite": "#FFDEAD",
    "navy": "#000080",
    "oldlace": "#FDF5E6",
    "olive": "#808000",
    "olivedrab": "#6B8E23",
    "orange": "#FFA500",
    "orangered": "#FF4500",
    "orchid": "#DA70D6",
    "palegoldenrod": "#EEE8AA",
    "palegreen": "#98FB98",
    "paleturquoise": "#AFEEEE",
    "palevioletred": "#DB7093",
    "papayawhip": "#FFEFD5",
    "peachpuff": "#FFDAB9",
    "peru": "#CD853F",
    "pink": "#FFC0CB",
    "plum": "#DDA0DD",
    "powderblue": "#B0E0E6",
    "purple": "#800080",
    "rebeccapurple": "#663399",
    "red": "#fe1e1f",  # "#FF0000",
    "rosybrown": "#BC8F8F",
    "royalblue": "#4169E1",
    "saddlebrown": "#8B4513",
    "salmon": "#FA8072",
    "sandybrown": "#F4A460",
    "seagreen": "#2E8B57",
    "seashell": "#FFF5EE",
    "sienna": "#A0522D",
    "silver": "#C0C0C0",
    "skyblue": "#87CEEB",
    "slateblue": "#6A5ACD",
    "slategray": "#708090",
    "snow": "#FFFAFA",
    "blackboard": "#393939",
    "springgreen": "#00FF7F",
    "steelblue": "#4682B4",
    "tan": "#D2B48C",
    "teal": "#008080",
    "thistle": "#D8BFD8",
    "tomato": "#FF6347",
    "turquoise": "#40E0D0",
    "violet": "#EE82EE",
    "wheat": "#F5DEB3",
    "white": "#FFFFFF",
    "whitesmoke": "#F5F5F5",
    "yellow": "#ffff36",  # "#FFFF00",
    "yellowgreen": "#9ACD32",
}


color_nicks = {  # color nicknames
    "bb": "blackboard",
    "lb": "lightblue",  # light
    "lg": "lightgreen",
    "lr": "orangered",
    "lc": "lightcyan",
    "ls": "lightsalmon",
    "ly": "lightyellow",
    "dr": "darkred",  # dark
    "db": "darkblue",
    "dg": "darkgreen",
    "dm": "darkmagenta",
    "dc": "darkcyan",
    "ds": "darksalmon",
    "dv": "darkviolet",
    "b1": "blue1",  # bootstrap5 colors
    "b2": "blue2",
    "b3": "blue3",
    "b4": "blue4",
    "b5": "blue5",
    "b6": "blue6",
    "b7": "blue7",
    "b8": "blue8",
    "b9": "blue9",
    "i1": "indigo1",
    "i2": "indigo2",
    "i3": "indigo3",
    "i4": "indigo4",
    "i5": "indigo5",
    "i6": "indigo6",
    "i7": "indigo7",
    "i8": "indigo8",
    "i9": "indigo9",
    "p1": "purple1",
    "p2": "purple2",
    "p3": "purple3",
    "p4": "purple4",
    "p5": "purple5",
    "p6": "purple6",
    "p7": "purple7",
    "p8": "purple8",
    "p9": "purple9",
    "r1": "red1",
    "r2": "red2",
    "r3": "red3",
    "r4": "red4",
    "r5": "red5",
    "r6": "red6",
    "r7": "red7",
    "r8": "red8",
    "r9": "red9",
    "o1": "orange1",
    "o2": "orange2",
    "o3": "orange3",
    "o4": "orange4",
    "o5": "orange5",
    "o6": "orange6",
    "o7": "orange7",
    "o8": "orange8",
    "o9": "orange9",
    "y1": "yellow1",
    "y2": "yellow2",
    "y3": "yellow3",
    "y4": "yellow4",
    "y5": "yellow5",
    "y6": "yellow6",
    "y7": "yellow7",
    "y8": "yellow8",
    "y9": "yellow9",
    "g1": "green1",
    "g2": "green2",
    "g3": "green3",
    "g4": "green4",
    "g5": "green5",
    "g6": "green6",
    "g7": "green7",
    "g8": "green8",
    "g9": "green9",
    "k1": "gray1",
    "k2": "gray2",
    "k3": "gray3",
    "k4": "gray4",
    "k5": "gray5",
    "k6": "gray6",
    "k7": "gray7",
    "k8": "gray8",
    "k9": "gray9",
    "a": "aqua",
    "b": "blue",
    "c": "cyan",
    "d": "gold",
    "f": "fuchsia",
    "g": "green",
    "i": "indigo",
    "k": "black",
    "m": "magenta",
    "n": "navy",
    "l": "lavender",
    "o": "orange",
    "p": "purple",
    "r": "red",
    "s": "salmon",
    "t": "tomato",
    "v": "violet",
    "y": "yellow",
    "w": "white",
}


# available colormap names:
cmaps_names = [
    "Accent",
    "Accent_r",
    "Blues",
    "Blues_r",
    "BrBG",
    "BrBG_r",
    "BuGn",
    "BuGn_r",
    "BuPu",
    "BuPu_r",
    "CMRmap",
    "CMRmap_r",
    "Dark2",
    "Dark2_r",
    "GnBu",
    "GnBu_r",
    "Greens",
    "Greens_r",
    "Greys",
    "Greys_r",
    "OrRd",
    "OrRd_r",
    "Oranges",
    "Oranges_r",
    "PRGn",
    "PRGn_r",
    "Paired",
    "Paired_r",
    "Pastel1",
    "Pastel1_r",
    "Pastel2",
    "Pastel2_r",
    "PiYG",
    "PiYG_r",
    "PuBu",
    "PuBuGn",
    "PuBuGn_r",
    "PuBu_r",
    "PuOr",
    "PuOr_r",
    "PuRd",
    "PuRd_r",
    "Purples",
    "Purples_r",
    "RdBu",
    "RdBu_r",
    "RdGy",
    "RdGy_r",
    "RdPu",
    "RdPu_r",
    "RdYlBu",
    "RdYlBu_r",
    "RdYlGn",
    "RdYlGn_r",
    "Reds",
    "Reds_r",
    "Set1",
    "Set1_r",
    "Set2",
    "Set2_r",
    "Set3",
    "Set3_r",
    "Spectral",
    "Spectral_r",
    "Wistia",
    "Wistia_r",
    "YlGn",
    "YlGnBu",
    "YlGnBu_r",
    "YlGn_r",
    "YlOrBr",
    "YlOrBr_r",
    "YlOrRd",
    "YlOrRd_r",
    "afmhot",
    "afmhot_r",
    "autumn",
    "autumn_r",
    "binary",
    "binary_r",
    "bone",
    "bone_r",
    "brg",
    "brg_r",
    "bwr",
    "bwr_r",
    "cividis",
    "cividis_r",
    "cool",
    "cool_r",
    "coolwarm",
    "coolwarm_r",
    "copper",
    "copper_r",
    "cubehelix",
    "cubehelix_r",
    "flag",
    "flag_r",
    "gist_earth",
    "gist_earth_r",
    "gist_gray",
    "gist_gray_r",
    "gist_heat",
    "gist_heat_r",
    "gist_ncar",
    "gist_ncar_r",
    "gist_rainbow",
    "gist_rainbow_r",
    "gist_stern",
    "gist_stern_r",
    "gist_yarg",
    "gist_yarg_r",
    "gnuplot",
    "gnuplot2",
    "gnuplot2_r",
    "gnuplot_r",
    "gray_r",
    "hot",
    "hot_r",
    "hsv",
    "hsv_r",
    "inferno",
    "inferno_r",
    "jet",
    "jet_r",
    "magma",
    "magma_r",
    "nipy_spectral",
    "nipy_spectral_r",
    "ocean",
    "ocean_r",
    "pink_r",
    "plasma",
    "plasma_r",
    "prism",
    "prism_r",
    "rainbow",
    "rainbow_r",
    "seismic",
    "seismic_r",
    "spring",
    "spring_r",
    "summer",
    "summer_r",
    "tab10",
    "tab10_r",
    "tab20",
    "tab20_r",
    "tab20b",
    "tab20b_r",
    "tab20c",
    "tab20c_r",
    "terrain",
    "terrain_r",
    "twilight",
    "twilight_r",
    "twilight_shifted",
    "twilight_shifted_r",
    "viridis",
    "viridis_r",
    "winter",
    "winter_r",
]

# default color palettes when using an index
palettes = (
    (
        [1.0, 0.75686275, 0.02745098],  # yellow5
        [0.99215686, 0.49411765, 0.07843137],  # orange5
        [0.8627451, 0.20784314, 0.27058824],  # red5
        [0.83921569, 0.2, 0.51764706],  # pink5
        [0.1254902, 0.78823529, 0.59215686],  # teal5
        [0.15686275, 0.65490196, 0.27058824],  # green5
        [0.09019608, 0.63529412, 0.72156863],  # cyan5
        [0.05098039, 0.43137255, 0.99215686],  # blue5
        [0.4, 0.0627451, 0.94901961],  # indigo5
        [0.67843137, 0.70980392, 0.74117647],  # gray5
    ),
    (
        (1.0, 0.832, 0.000),  # gold
        (0.960, 0.509, 0.188),
        (0.901, 0.098, 0.194),
        (0.235, 0.85, 0.294),
        (0.46, 0.48, 0.000),
        (0.274, 0.941, 0.941),
        (0.0, 0.509, 0.784),
        (0.1, 0.1, 0.900),
        (0.902, 0.7, 1.000),
        (0.941, 0.196, 0.901),
    ),
    (
        (1.0, 0.832, 0),  # gold
        (0.59, 0.0, 0.09),  # dark red
        (0.5, 0.5, 0),  # yellow-green
        (0.0, 0.66, 0.42),  # green blue
        (0.5, 1.0, 0.0),  # green
        (0.0, 0.18, 0.65),  # blue
        (0.4, 0.0, 0.4),  # plum
        (0.4, 0.0, 0.6),
        (0.2, 0.4, 0.6),
        (0.1, 0.3, 0.2),
    ),
    (
        (0.010, 0.0706, 0.098),  #  -> black
        (0.0196, 0.369, 0.447),
        (0.0745, 0.573, 0.584),
        (0.584, 0.820, 0.741),
        (0.914, 0.847, 0.663),
        (0.929, 0.616, 0.149),
        (0.788, 0.412, 0.110),
        (0.729, 0.259, 0.0902),
        (0.678, 0.153, 0.110),
        (0.604, 0.153, 0.165),  #  -> red3
    ),
    (
        (0.345, 0.188, 0.071),  #  -> orange1
        (0.498, 0.314, 0.161),
        (0.573, 0.404, 0.239),
        (0.651, 0.545, 0.400),
        (0.714, 0.678, 0.569),
        (0.761, 0.773, 0.671),
        (0.643, 0.675, 0.533),
        (0.396, 0.427, 0.298),
        (0.255, 0.282, 0.204),
        (0.200, 0.239, 0.165),  #  -> blackboard
    ),
    (
        (0.937, 0.969, 0.820),  #  -> beige
        (0.729, 0.851, 0.714),
        (0.671, 0.639, 0.396),
        (0.447, 0.180, 0.180),
        (0.259, 0.055, 0.082),  #  -> red1
        (0.937, 0.969, 0.820),  #  -> beige
        (0.729, 0.851, 0.714),
        (0.671, 0.639, 0.396),
        (0.447, 0.180, 0.180),
        (0.259, 0.055, 0.082),  #  -> red1
    ),
    (
        (0.933, 0.298, 0.443),  #  -> red6
        (0.996, 0.824, 0.431),
        (0.082, 0.835, 0.631),
        (0.094, 0.537, 0.690),
        (0.035, 0.231, 0.294),  #  -> cyan1
        (0.933, 0.298, 0.443),  #  -> red6
        (0.996, 0.824, 0.431),
        (0.082, 0.835, 0.631),
        (0.094, 0.537, 0.690),
        (0.035, 0.231, 0.294),  #  -> cyan1
    ),
)


emoji = {
    ":bomb:": "\U0001f4a5",
    ":sparks:": "\U00002728",
    ":thumbup:": "\U0001f44d",
    ":target:": "\U0001f3af",
    ":save:": "\U0001f4be",
    ":noentry:": "\U000026d4",
    ":video:": "\U0001f4fd",
    ":lightning:": "\U000026a1",
    ":camera:": "\U0001f4f8",
    ":times:": "\U0000274c",
    ":world:": "\U0001f30d",
    ":rainbow:": "\U0001f308",
    ":idea:": "\U0001f4a1",
    ":pin:": "\U0001f4cc",
    ":construction:": "\U0001f6a7",
    ":rocket:": "\U0001f680",
    ":hourglass:": "\U000023f3",
    ":prohibited:": "\U0001f6ab",
    ":checked:": "\U00002705",
    ":smile:": "\U0001f642",
    ":sad:": "\U0001f612",
    ":star:": "\U00002b50",
    ":zzz:": "\U0001f4a4",
    ":mu:": "\U000003bc",
    ":pi:": "\U000003c0",
    ":sigma:": "\U000003c3",
    ":rightarrow:": "\U000027a1",
}


# terminal or notebook can do color print
def _has_colors(stream):
    import builtins
    ip = getattr(builtins, "get_ipython", None)
    if ip is not None and ip() is not None:
        return True
    if not hasattr(stream, "isatty"):
        return False
    return stream.isatty()


_terminal_has_colors = _has_colors(sys.stdout)


def _is_sequence(arg):
    """Check if input is an iterable sequence but not a text scalar."""
    if isinstance(arg, (str, bytes)):
        return False
    return hasattr(arg, "__iter__")


def _get_named_colors():
    """Lazily create a vtkNamedColors instance."""
    global _named_colors
    if _named_colors is None:
        _named_colors = vtki.new("NamedColors")
    return _named_colors


@lru_cache(maxsize=1024)
def _hex_to_rgb_cached(hx: str) -> tuple:
    """Convert a valid #RRGGBB hex string to normalized RGB tuple."""
    h = hx.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex color '{hx}'")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


@lru_cache(maxsize=4096)
def _get_color_from_string(name: str) -> tuple:
    """Resolve a string color name/nickname/hex to normalized RGB tuple."""
    c = name.replace("grey", "gray").replace(" ", "").lower()
    if 0 < len(c) < 3:
        c = color_nicks.get(c, "")
        if not c:
            return (0.5, 0.5, 0.5)

    if c in colors:
        c = colors[c]

    if c.startswith("#"):
        try:
            return _hex_to_rgb_cached(c)
        except ValueError:
            vedo.logger.error(f"in get_color(): Wrong hex color {name}")
            return (0.5, 0.5, 0.5)

    named_colors = _get_named_colors()
    if hasattr(named_colors, "IsColor"):
        color_exists = bool(named_colors.IsColor(c))
    elif hasattr(named_colors, "ColorExists"):
        color_exists = bool(named_colors.ColorExists(c))
    else:
        color_exists = True

    if not color_exists:
        vedo.logger.warning(f"in get_color(): unknown color name '{name}'")
        return (0.5, 0.5, 0.5)
    rgba = [0, 0, 0, 0]
    named_colors.GetColor(c, rgba)
    return (rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0)


def get_color(rgb=None, hsv=None):
    """
    Convert a color or list of colors to (r,g,b) format from many different input formats.

    Set `hsv` to input as (hue, saturation, value).

    Examples:
         - `RGB    = (255, 255, 255)` corresponds to white
         - `rgb    = (1,1,1)` is again white
         - `hex    = #FFFF00` is yellow
         - `string = 'white'`
         - `string = 'w'` is white nickname
         - `string = 'dr'` is darkred
         - `string = 'red4'` is a shade of red
         - `int    =  7` picks color nr. 7 in a predefined color list
         - `int    = -7` picks color nr. 7 in a different predefined list


    Examples:
        - [colorcubes.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/colorcubes.py)

            ![](https://vedo.embl.es/images/basic/colorcubes.png)
    """
    # recursion, return a list if input is list of colors:
    if _is_sequence(rgb):
        try:
            if len(rgb) == 0:
                return (0.5, 0.5, 0.5)
            if _is_sequence(rgb[0]) or isinstance(rgb[0], str) or len(rgb) > 4:
                return [get_color(sc) for sc in rgb]
        except (TypeError, IndexError):
            pass

    if isinstance(rgb, str):
        try:
            rgb = int(rgb)
        except (ValueError, TypeError):
            pass

    c = hsv2rgb(hsv) if hsv is not None else rgb

    if _is_sequence(c):
        arr = np.asarray(c, dtype=float)
        if arr.size < 3:
            return (0.5, 0.5, 0.5)
        if np.max(arr[:3]) <= 1:
            return tuple(arr.tolist())
        return tuple((arr / 255.0).tolist())

    if isinstance(c, str):
        return _get_color_from_string(c)

    if isinstance(c, (int, float, np.number)):  # color number
        return palettes[vedo.settings.palette % len(palettes)][abs(int(c)) % 10]

    return (0.5, 0.5, 0.5)


def get_color_name(c) -> str:
    """Find the name of the closest color."""
    global _colors_rgb_cache
    c = np.array(get_color(c))[:3]  # reformat to rgb
    if _colors_rgb_cache is None:
        _colors_rgb_cache = {
            key: np.array(_get_color_from_string(key))[:3] for key in colors
        }
    mdist = 99.0
    kclosest = ""
    for key, ci in _colors_rgb_cache.items():
        d = np.linalg.norm(c - ci)
        if d < mdist:
            mdist = d
            kclosest = key
    return kclosest


_vtk_math = None


def _get_vtk_math():
    global _vtk_math
    if _vtk_math is None:
        _vtk_math = vtki.new("Math")
    return _vtk_math


def hsv2rgb(hsv: list) -> list:
    """Convert HSV to RGB color."""
    rgb = [0, 0, 0]
    _get_vtk_math().HSVToRGB(hsv, rgb)
    return rgb


def rgb2hsv(rgb: list) -> list:
    """Convert RGB to HSV color."""
    hsv = [0, 0, 0]
    _get_vtk_math().RGBToHSV(get_color(rgb), hsv)
    return hsv


def rgb2hex(rgb: list) -> str:
    """Convert RGB to Hex color."""
    arr = np.clip(np.asarray(rgb, dtype=float)[:3], 0, 1)
    return "#%02x%02x%02x" % (round(arr[0] * 255), round(arr[1] * 255), round(arr[2] * 255))


def hex2rgb(hx: str) -> list:
    """Convert Hex to rgb color."""
    return _hex_to_rgb_cached(hx)


def color_map(value, name="jet", vmin=None, vmax=None):
    """
    Map a real value in range [vmin, vmax] to a (r,g,b) color scale.

    Return the (r,g,b) color, or a list of (r,g,b) colors.

    Args:
        value (float, list):
            scalar value to transform into a color
        name (str, matplotlib.colors.LinearSegmentedColormap):
            color map name

    Very frequently used color maps are:

        ![](https://user-images.githubusercontent.com/32848391/50738804-577e1680-11d8-11e9-929e-fca17a8ac6f3.jpg)

    A more complete color maps list:

        ![](https://matplotlib.org/1.2.1/_images/show_colormaps.png)

    .. note:: Can also directly use and customize a matplotlib color map

    Examples:
        ```python
        import matplotlib
        from vedo import color_map
        rgb = color_map(0.2, matplotlib.colormaps["jet"], 0, 1)
        print("rgb =", rgb)  # [0.0, 0.3, 1.0]
        ```

    Examples:
        - [plot_bars.py](https://github.com/marcomusy/vedo/tree/master/examples/pyplot/plot_bars.py)

            <img src="https://vedo.embl.es/images/pyplot/plot_bars.png" width="400"/>

    """
    is_array = _is_sequence(value)

    if is_array:
        values = np.asarray(value, dtype=float)
        if vmin is None:
            vmin = np.nanmin(values)
        if vmax is None:
            vmax = np.nanmax(values)
        values = np.clip(values, vmin, vmax)
        denom = vmax - vmin
        if denom == 0:
            values = np.zeros_like(values)
        else:
            values = (values - vmin) / denom
    else:
        if vmin is None:
            vedo.logger.warning("in color_map() you must specify vmin! Assume 0.")
            vmin = 0
        if vmax is None:
            vedo.logger.warning("in color_map() you must specify vmax! Assume 1.")
            vmax = 1
        if vmax == vmin:
            values = [0.0]
        else:
            values = [(value - vmin) / (vmax - vmin)]

    _setup_colormaps()

    if isinstance(name, str):
        try:
            mp = matplotlib.colormaps[name]
        except KeyError:
            vedo.logger.error(f"in color_map(), no color map with name '{name}'")
            vedo.logger.error(
                f"Available color maps are:\n{list(matplotlib.colormaps.keys())}"
            )
            if is_array:
                return np.full((len(values), 3), 0.5)
            return (0.5, 0.5, 0.5)
    else:
        mp = name  # assume matplotlib.colors.LinearSegmentedColormap
    result = mp(values)[:, [0, 1, 2]]

    if is_array:
        return result
    return result[0]


def build_palette(color1, color2, n, hsv=True) -> np.ndarray:
    """
    Generate N colors starting from `color1` to `color2`
    by linear interpolation in HSV or RGB spaces.

    Args:
        n (int):
            number of output colors.
        color1 (color):
            first color.
        color2 (color):
            second color.
        hsv (bool):
            if `False`, interpolation is calculated in RGB space.

    Examples:
        - [mesh_custom.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/mesh_custom.py)

            ![](https://vedo.embl.es/images/basic/mesh_custom.png)
    """
    if hsv:
        color1 = rgb2hsv(color1)
        color2 = rgb2hsv(color2)
    else:
        color1 = get_color(color1)
        color2 = get_color(color2)
    c1 = np.asarray(color1)
    c2 = np.asarray(color2)
    cols = []
    for f in np.linspace(0, 1, n, endpoint=True):
        c = c1 * (1 - f) + c2 * f
        if hsv:
            c = np.array(hsv2rgb(c))
        cols.append(c)
    return np.array(cols)


def _check_lut_range(vmin, vmax, logscale=False):
    """Validate before handing a range to VTK (which can silently replace it)."""
    vmin, vmax = float(vmin), float(vmax)
    if not (math.isfinite(vmin) and math.isfinite(vmax) and math.isfinite(vmax - vmin)):
        raise ValueError("vmin, vmax and their difference must be finite")
    if vmin > vmax:
        raise ValueError("vmin must be less than or equal to vmax")
    if logscale and vmin < 0 < vmax:
        raise ValueError("a logarithmic color range cannot cross zero")
    return vmin, vmax


def _discrete_lut(values, rgba, lo, hi):
    """Expand inclusive upper limits into VTK's equal-width bins."""
    # Only boundaries inside the requested range matter. Extend the first
    # and last colors to the ends of the range, including a clipped range.
    first, last = np.searchsorted(values, [lo, hi]).clip(max=len(values) - 1)
    if first == last:
        return rgba[first : first + 1]
    limits = values[first:last]
    span = hi - lo
    gap = np.diff(limits, append=hi).min()
    # Leave a distinct bin for hi even when the last limit is very close
    # to it. Fail explicitly instead of merging colors or allocating an
    # unbounded table (2**24 four-byte entries occupy 64 MiB).
    resolution = span / float(gap)
    if resolution >= 2**24:
        raise ValueError("discrete color limits are too close for a lookup table")
    size = max(256, math.ceil(resolution) + 1)
    if span < np.finfo(float).tiny * size:
        raise ValueError("discrete color range is too small for VTK to resolve")
    # Match vtkLookupTable's shift then scale, including the bin at each limit.
    ends = ((limits - lo) * (size / span)).astype(np.int64) + 1
    counts = np.diff(ends, prepend=0, append=size)
    if np.any(counts <= 0):
        raise ValueError("discrete color limits must occupy distinct bins")
    return np.repeat(rgba[first : last + 1], counts, axis=0)


def build_lut(
    colorlist,
    vmin=None,
    vmax=None,
    below_color=None,
    above_color=None,
    nan_color=None,
    below_alpha=1,
    above_alpha=1,
    nan_alpha=1,
    interpolate=False,
) -> vtki.vtkLookupTable:
    """
    Generate colors in a lookup table (LUT).

    Return the `vtkLookupTable` object. This can be fed into `cmap()` method.

    Args:
        colorlist (list):
            a list in the form `[(scalar1, [r,g,b]), (scalar2, 'blue', alpha), ...]`.
        vmin (float):
            specify minimum value of scalar range
        vmax (float):
            specify maximum value of scalar range
        below_color (color):
            color for scalars below the minimum in range
        below_alpha (float):
            opacity for scalars below the minimum in range
        above_color (color):
            color for scalars above the maximum in range
        above_alpha (float):
            alpha for scalars above the maximum in range
        nan_color (color):
            color for invalid (nan) scalars
        nan_alpha (float):
            alpha for invalid (nan) scalars
        interpolate (bool):
            Interpolate RGBA between scalar values. Otherwise each scalar is
            an inclusive upper limit, rounded to the end of its VTK bin.
            The last color extends to vmax. Limits requiring more than
            2**24 bins raise ValueError instead of losing a category.

    Examples:
        - [mesh_lut.py](https://github.com/marcomusy/vedo/tree/master/examples/basic/mesh_lut.py)

            ![](https://vedo.embl.es/images/basic/mesh_lut.png)
    """
    # Keep color and opacity together. As in vtkColorTransferFunction,
    # the last control at a repeated scalar wins.
    controls = {}
    for scalar, color, *extra in colorlist:
        scalar = float(scalar)
        if not math.isfinite(scalar):
            raise ValueError("build_lut() control positions must be finite")
        controls[scalar] = (*get_color(color)[:3], extra[0] if extra else 1.0)
    if not controls:
        raise ValueError("build_lut() requires at least one color")
    values = np.array(sorted(controls), dtype=float)
    rgba = np.array([controls[x] for x in values])
    x0, x1 = _check_lut_range(
        values[0] if vmin is None else vmin, values[-1] if vmax is None else vmax
    )

    if interpolate:
        samples = np.linspace(x0, x1, max(256, len(values)))
        rgba = np.column_stack([np.interp(samples, values, channel) for channel in rgba.T])
    table = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
    if not interpolate:
        table = _discrete_lut(values, table, x0, x1)

    lut = vtki.new("LookupTable")
    lut.SetRange(x0, x1)
    lut.SetTable(vedo.utils.numpy2vtk(table))
    if below_color is not None:
        lut.SetBelowRangeColor(*get_color(below_color)[:3], below_alpha)
        lut.SetUseBelowRangeColor(True)
    if above_color is not None:
        lut.SetAboveRangeColor(*get_color(above_color)[:3], above_alpha)
        lut.SetUseAboveRangeColor(True)
    if nan_color is not None:
        lut.SetNanColor(*get_color(nan_color)[:3], nan_alpha)

    lut.Build()
    return lut


#########################################################################
def printc(
    *strings,
    c=None,
    bc=None,
    bold=True,
    italic=False,
    blink=False,
    underline=False,
    strike=False,
    dim=False,
    invert=False,
    box="",
    link="",
    end="\n",
    flush=True,
    delay=0,
    return_string=False,
):
    """
    Print to terminal in color (any color!).

    Args:
        c (color):
            foreground color name or (r,g,b)
        bc (color):
            background color name or (r,g,b)
        bold (bool):
            boldface [True]
        italic (bool):
            italic [False]
        blink (bool):
            blinking text [False]
        underline (bool):
            underline text [False]
        strike (bool):
            strike through text [False]
        dim (bool):
            make text look dimmer [False]
        invert (bool):
            invert background and forward colors [False]
        box (bool):
            print a box with specified text character ['']
        link (str):
            print a clickable url link (works on Linux)
            (must press Ctrl+click to open the link)
        flush (bool):
            flush buffer after printing [True]
        delay (float):
            print only every `delay` seconds
        return_string (bool):
            return the string without printing it [False]
        end (str):
            the end character to be printed [newline]

    Examples:
        ```python
        from vedo.colors import printc
        printc('anything', c='tomato', bold=False, end=' ')
        printc('anything', 455.5, c='lightblue')
        printc(299792.48, c=4)
        ```

    Examples:
        - [printc.py](https://github.com/marcomusy/vedo/tree/master/examples/extras/printc.py)

        ![](https://user-images.githubusercontent.com/32848391/50739010-2bfc2b80-11da-11e9-94de-011e50a86e61.jpg)
    """

    if delay:
        tm = time()
        if tm - _printc_delay_timestamp[0] > delay:
            _printc_delay_timestamp[0] = tm
        else:
            return ""  # skip print

    if not vedo.settings.enable_print_color or not _terminal_has_colors:
        if return_string:
            return "".join(map(str, strings))
        else:
            print(*strings, end=end, flush=flush)
            return ""

    try:  # -------------------------------------------------------------
        txt = str()
        ns = len(strings) - 1
        separator = " "
        offset = 0
        for i, s in enumerate(strings):
            if i == ns:
                separator = ""
            if ":" in repr(s):
                for k in emoji:
                    if k in str(s):
                        s = s.replace(k, emoji[k])
                        offset += 1
                for k, rp in vedo.shapes._reps:  # check symbols in shapes._reps
                    if k in str(s):
                        s = s.replace(k, rp)
                        offset += 1

            txt += str(s) + separator

        special, cseq = "", ""
        oneletter_colors = {
            "k": "\u001b[30m",  # because these are supported by most terminals
            "r": "\u001b[31m",
            "g": "\u001b[32m",
            "y": "\u001b[33m",
            "b": "\u001b[34m",
            "m": "\u001b[35m",
            "c": "\u001b[36m",
            "w": "\u001b[37m",
        }

        if c is not None:
            if c is True:
                c = "g"
            elif c is False:
                c = "r"

            if isinstance(c, str) and c in oneletter_colors:
                cseq += oneletter_colors[c]
            else:
                r, g, b = get_color(c)  # not all terms support this syntax
                cseq += f"\x1b[38;2;{int(r * 255)};{int(g * 255)};{int(b * 255)}m"

        if bc:
            if bc in oneletter_colors:
                cseq += oneletter_colors[bc]
            else:
                r, g, b = get_color(bc)
                cseq += f"\x1b[48;2;{int(r * 255)};{int(g * 255)};{int(b * 255)}m"

        if box is True:
            box = "-"
        if underline and not box:
            special += "\x1b[4m"
        if strike and not box:
            special += "\x1b[9m"
        if dim:
            special += "\x1b[2m"
        if invert:
            special += "\x1b[7m"
        if bold:
            special += "\x1b[1m"
        if italic:
            special += "\x1b[3m"
        if blink:
            special += "\x1b[5m"

        if box and "\n" not in txt:
            box = box[0]
            boxv = box
            if box in ["_", "=", "-", "+", "~"]:
                boxv = "|"

            if box in ("_", "."):
                outtxt = special + cseq + " " + box * (len(txt) + offset + 2) + " \n"
                outtxt += boxv + " " * (len(txt) + 2) + boxv + "\n"
            else:
                outtxt = special + cseq + box * (len(txt) + offset + 4) + "\n"

            outtxt += boxv + " " + txt + " " + boxv + "\n"

            if box == "_":
                outtxt += "|" + box * (len(txt) + offset + 2) + "|" + reset + end
            else:
                outtxt += box * (len(txt) + offset + 4) + reset + end

            sys.stdout.write(outtxt)

        else:
            out = special + cseq + txt + reset

            if link:
                # embed a link in the terminal
                out = f"\x1b]8;;{link}\x1b\\{out}\x1b]8;;\x1b\\"

            if return_string:
                return out + end
            else:
                sys.stdout.write(out + end)

    except Exception:  # ----------------------------------------- fallback
        if return_string:
            return "".join(map(str, strings))

        try:
            print(*strings, end=end)
        except UnicodeEncodeError as e:
            print(e, end=end)

    if flush:
        sys.stdout.flush()
    return ""


def printd(*strings, q=False):
    """
    Print debug information about the environment where the printd() is called.
    Local variables are printed out with their current values.

    Use `q` to quit (exit) the python session after the printd call.
    """
    from inspect import currentframe, getframeinfo

    cf = currentframe().f_back
    cfi = getframeinfo(cf)

    fname = os.path.basename(getframeinfo(cf).filename)
    print(
        "\x1b[7m\x1b[3m\x1b[37m" + fname + " line:\x1b[1m" + str(cfi.lineno) + reset,
        end="",
    )
    print("\x1b[3m\x1b[37m\x1b[2m", "\U00002501" * 30, ctime(), reset)
    if strings:
        print("    \x1b[37m\x1b[1mMessage : ", *strings)
    print("    \x1b[37m\x1b[1mFunction:\x1b[0m\x1b[37m " + str(cfi.function))
    print("    \x1b[1mLocals  :" + reset)
    for loc in cf.f_locals.keys():
        obj = cf.f_locals[loc]
        var = repr(obj)
        if "module " in var:
            continue
        if "function " in var:
            continue
        if "class " in var:
            continue
        if loc.startswith("_"):
            continue
        if hasattr(obj, "name") and hasattr(obj, "GetPosition"):
            oname = str(obj.name) if obj.name else str(type(obj))
            var = oname + ", at " + vedo.utils.precision(obj.GetPosition(), 3)

        var = var.replace("vtkmodules.", "")
        print("      \x1b[37m", loc, "\t\t=", var[:60].replace("\n", ""), reset)
        if vedo.utils.is_sequence(obj) and len(obj) > 4:
            try:
                print(
                    "           \x1b[37m\x1b[2m\x1b[3m len:",
                    len(obj),
                    " min:",
                    vedo.utils.precision(min(obj), 4),
                    " max:",
                    vedo.utils.precision(max(obj), 4),
                    reset,
                )
            except (TypeError, ValueError):
                pass

    if q:
        print(f"    \x1b[1m\x1b[37mExiting python now (q={bool(q)}).\x1b[0m\x1b[37m")
        sys.exit(0)
    sys.stdout.flush()
