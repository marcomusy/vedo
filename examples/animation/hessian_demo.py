"""Explore the Hessian of a scalar field.
Click the surface to evaluate at a new point."""

from math import atan2, cos, exp, hypot, sin
import vedo


def surface(x, y):
    """Evaluate the height of the illustrative surface."""
    # Each Gaussian has an amplitude, center x and y, and widths x and y.
    gaussians = (
        (-0.75, -2.35, 0.00, 1.35, 1.65),
        (1.25, 1.70, 1.55, 0.62, 0.62),
        (-1.35, 1.70, -1.55, 0.62, 0.62),
    )

    def gaussian(x, y, amplitude, cx, cy, sx, sy):
        return amplitude * exp(-0.5 * (((x - cx) / sx)**2 + ((y - cy) / sy)**2))

    baseline = 0.0
    # Accumulate the baseline's first and second derivatives at the origin.
    gx = gy = xx = xy = yy = 0.0
    for amplitude, cx, cy, sx, sy in gaussians:
        baseline += gaussian(x, y, amplitude, cx, cy, sx, sy)
        at_origin = gaussian(0, 0, amplitude, cx, cy, sx, sy)
        dx, dy = cx / sx**2, cy / sy**2
        gx += at_origin * dx
        gy += at_origin * dy
        xx += at_origin * (dx**2 - 1 / sx**2)
        xy += at_origin * dx * dy
        yy += at_origin * (dy**2 - 1 / sy**2)

    # Cancel the baseline slope and supply the missing curvature at the origin.
    target_xx, target_xy, target_yy = -0.60, 0.57, 0.07
    polynomial = -gx * x - gy * y + 0.5 * (
        (target_xx - xx) * x**2 + 2 * (target_xy - xy) * x * y + (target_yy - yy) * y**2
    )
    envelope = gaussian(x, y, 1, 0, 0, 0.85, 0.85)
    return baseline + envelope * polynomial


def hessian(x, y, step=1e-3):
    """Estimate the second partial derivatives with centered differences."""
    center = surface(x, y)
    xx = (surface(x + step, y) - 2 * center + surface(x - step, y)) / step**2
    yy = (surface(x, y + step) - 2 * center + surface(x, y - step)) / step**2
    xy = (
        surface(x + step, y + step) - surface(x + step, y - step)
        - surface(x - step, y + step) + surface(x - step, y - step)
    ) / (4 * step**2)
    return xx, xy, yy


def eigenpairs(xx, xy, yy):
    """Return eigenvalues and corresponding unit eigenvectors in ascending order."""
    mean = (xx + yy) / 2
    radius = hypot((xx - yy) / 2, xy)
    angle = 0.5 * atan2(2 * xy, xx - yy)
    low_direction = (-sin(angle), cos(angle))
    high_direction = (cos(angle), sin(angle))
    return (mean - radius, low_direction), (mean + radius, high_direction)


def stationary_point(x, y):
    """Use Newton's method to find a nearby point with zero gradient."""
    step = 1e-5
    for _ in range(20):
        gx = (surface(x + step, y) - surface(x - step, y)) / (2 * step)
        gy = (surface(x, y + step) - surface(x, y - step)) / (2 * step)
        if hypot(gx, gy) < 1e-9:
            return x, y
        xx, xy, yy = hessian(x, y)
        determinant = xx * yy - xy**2
        x -= (yy * gx - xy * gy) / determinant
        y -= (xx * gy - xy * gx) / determinant
    raise RuntimeError("The stationary point search did not converge.")


class HessianExplorer(vedo.Plotter):
    """Keep the views and controls in sync as the selected point moves."""

    def __init__(self):
        vedo.settings.default_font = "Spears"
        self.x_limits = (-4.2, 3.8)
        self.y_limits = (-3.2, 3.2)
        self.text_color = "#263346"
        self.curve_colors = ("#b62d53", "#245fab")
        self.press_position = None

        # Viewports divide the window into a left 3D view and a right readout.
        viewports = [
            {"bottomleft": (0, 0), "topright": (0.67, 1), "bg": "#f8fafc"},
            {"bottomleft": (0.67, 0), "topright": (1, 1), "bg": "#eaf0f6"},
        ]
        super().__init__(
            shape=viewports, size=(1180, 700), sharecam=False,
            title="Hessian explorer",
        )
        self._show_views()
        self._add_controls()
        self._update_point(0, 0)

    def _surface_mesh(self, samples=81):
        """Sample the function on a rectangular grid and color the mesh by height."""
        # Grid resolution counts cells, so use one fewer cell than vertices per axis.
        mesh = vedo.Grid(pos=(*self.x_limits, *self.y_limits), res=(samples-1, samples-1))
        mesh.wireframe(False).lw(0).compute_normals()
        z = [surface(x, y) for x, y, _ in mesh.coordinates]
        mesh.coordinates[:, 2] = z
        mesh.pointdata["z"] = z
        mesh.cmap("PRGn", "z").lighting("default", ambient=0.55, diffuse=0.45, specular=0.1)
        return mesh

    def _eigenvector_curve(self, x, y, direction):
        """Trace an eigenvector direction along the surface near the selected point."""
        dx, dy = direction
        start, stop = -0.75, 0.75
        # Shorten the line segment if it would extend beyond the surface's x or y limits.
        for coordinate, component, limits in ((x, dx, self.x_limits), (y, dy, self.y_limits)):
            if abs(component) > 1e-12:
                low, high = sorted((bound - coordinate) / component for bound in limits)
                start, stop = max(start, low), min(stop, high)
        points = []
        for i in range(41):
            distance = start + (stop - start) * i / 40
            px, py = x + distance * dx, y + distance * dy
            # Lift the line slightly so that it stays visible above the mesh.
            points.append((px, py, surface(px, py) + 0.028))
        return points

    def _show_views(self):
        """Draw the surface on the left and the Hessian readout on the right."""
        self.mesh = self._surface_mesh()
        # The marker, lines, axes, and flagposts are visual guides. Picks hit the mesh.
        axes = vedo.Axes(self.mesh, ztitle="f(x, y)", c="#65748a").pickable(False)
        self.marker = vedo.Sphere(r=0.075, c="white").lighting("off").pickable(False)
        eigenpairs_at_origin = eigenpairs(*hessian(0, 0))
        self.curves = []
        for eigenpair, color in zip(eigenpairs_at_origin, self.curve_colors):
            _, direction = eigenpair
            points = self._eigenvector_curve(0, 0, direction)
            curve = vedo.Line(points, lw=5, c=color).pickable(False)
            self.curves.append(curve)
        landmarks = []
        for text, point, offset in (
            ("Flat minimum", stationary_point(-2, 0), (0, 0, 0.65)),
            ("Sharp maximum", stationary_point(1.5, 1.5), (0, 0, 0.42)),
            ("Sharp minimum", stationary_point(1.5, -1.5), (0.25, -0.5, 1.5)),
            ("Saddle", (0, 0), (0, 0, 0.45)),
        ):
            anchor = (*point, surface(*point))
            landmarks.append(
                self.mesh.flagpost(text, point=anchor, offset=offset, s=0.8, c="white", bc="k3")
            )
        camera = {
            "pos": (5.0, -14.8, 10.6),
            "focal_point": (-0.5, 0, 0),
            "viewup": (0, 0, 1),
        }
        self.show(
            self.mesh, axes, self.marker, *self.curves, *landmarks, __doc__,
            at=0, camera=camera, resetcam=False, interactive=False,
        )

        # Text2D positions run from 0 to 1 within the panel, starting at its lower left.
        heading = vedo.Text2D("Hessian", pos=(0.10, 0.93), s=2.15, c=self.text_color, bold=True)
        self.readout = vedo.Text2D("", pos=(0.10, 0.82), s=1.20, c=self.text_color, font="Courier")
        self.eigenvalue_labels = [
            vedo.Text2D("", pos=(0.10, y), s=1.18, c=color)
            for y, color in zip((0.51, 0.45), self.curve_colors)
        ]
        self.show(
            heading, self.readout, *self.eigenvalue_labels, at=1, interactive=False,
        )

    def _add_controls(self):
        """Connect the sliders and the mouse callbacks."""
        instructions = vedo.Text2D(
            "Click to select. Drag to rotate.", pos=(0.10, 0.33), s=0.86, c=self.text_color,
        )
        self.at(1).add(instructions)
        # Slider positions use window-sized units measured from this panel's lower left.
        self.x_slider = self.add_slider(
            self._on_slider, *self.x_limits, value=0, title="x",
            pos=((0.06, 0.21), (0.28, 0.21)), c=self.text_color,
        )
        self.y_slider = self.add_slider(
            self._on_slider, *self.y_limits, value=0, title="y",
            pos=((0.06, 0.10), (0.28, 0.10)), c=self.text_color,
        )

        # The camera reports Interaction while dragging and EndInteraction on release.
        self.add_callback("LeftButtonPress", self._on_press, priority=1, enable_picking=False)
        self.add_callback("Interaction", self._on_drag, enable_picking=False)
        self.add_callback("EndInteraction", self._on_release, enable_picking=False)

    def _on_slider(self, _widget, _event):
        self._update_point(self.x_slider.value, self.y_slider.value)

    def _on_press(self, event):
        # picked2d gives the mouse position in window pixels, even with picking disabled.
        self.press_position = self.picked2d if event.at == 0 else None

    def _on_drag(self, _event):
        if self.press_position is None:
            return
        start_x, start_y = self.press_position
        mouse_x, mouse_y = self.picked2d
        if hypot(mouse_x - start_x, mouse_y - start_y) > 5:
            self.press_position = None

    def _on_release(self, event):
        start = self.press_position
        self.press_position = None
        if start is None or event.at != 0:
            return
        mouse_x, mouse_y = self.picked2d
        if hypot(mouse_x - start[0], mouse_y - start[1]) > 5:
            return

        # Now that we know it was a click, ask vedo what 3D object is under the mouse.
        pick = self.fill_event()
        if pick.object is not self.mesh or pick.picked3d is None:
            return
        x, y, _ = pick.picked3d
        self.x_slider.value = min(max(x, self.x_limits[0]), self.x_limits[1])
        self.y_slider.value = min(max(y, self.y_limits[0]), self.y_limits[1])
        self._update_point(self.x_slider.value, self.y_slider.value)

    def _update_point(self, x, y):
        """Recompute the Hessian and update the existing scene objects."""
        xx, xy, yy = hessian(x, y)
        determinant = xx * yy - xy**2
        self.marker.pos(x, y, surface(x, y) + 0.065)
        self.readout.text(
            f"p = ({x:.2f}, {y:.2f})\n\n"
            f"[ {xx:6.2f} {xy:6.2f} ]\n"
            f"[ {xy:6.2f} {yy:6.2f} ]\n\n"
            f"det H = {determinant:.3g}"
        )
        for index, ((value, direction), curve, label) in enumerate(
            zip(eigenpairs(xx, xy, yy), self.curves, self.eigenvalue_labels), start=1
        ):
            curve.coordinates = self._eigenvector_curve(x, y, direction)
            label.text(f"Eigenvalue {index}   {value:+.2f}")
        self.render()


if __name__ == "__main__":
    HessianExplorer().interactive().close()
