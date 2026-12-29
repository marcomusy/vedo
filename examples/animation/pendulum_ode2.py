"""Spherical pendulum. Press t to toggle the trace and c to clear it."""
from math import cos, sin, tan

import numpy as np
from vedo import Axes, Line, Plotter, Sphere, Text2D

length = 4.5
g = 9.81
dt = 0.02


def derivatives(state):
    theta_dot, phi_dot, theta, phi = state
    theta_ddot = (phi_dot**2 * cos(theta) - g / length) * sin(theta)
    phi_ddot = -2 * theta_dot * phi_dot / tan(theta)
    return np.array([theta_ddot, phi_ddot, theta_dot, phi_dot])


def rk4_step(state):
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * dt * k1)
    k3 = derivatives(state + 0.5 * dt * k2)
    k4 = derivatives(state + dt * k3)
    return state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6


def position(state):
    # Measure theta from the downward vertical, with z pointing up.
    theta, phi = state[2:]
    radius = length * sin(theta)
    return (radius * cos(phi), radius * sin(phi), -length * cos(theta))


def main():
    state = np.array([0.0, 0.5, 1.5, 0.0])
    time = 0.0
    origin = (0, 0, 0)
    start = position(state)
    pivot = Sphere(origin, r=0.08, c="black")
    bob = Sphere(start, r=0.6, c="blue")
    rod = Line(origin, start, lw=6, c="black")
    bob.add_trail(n=1000, lw=3, c=(165, 185, 255)).update_trail()
    axes = Axes(xrange=(-5, 5), yrange=(-5, 5), zrange=(-5, 1))
    clock = Text2D("Time: 0.0 seconds", pos="top-left", c="black")
    help_text = Text2D("t  toggle trace    c  clear trace", pos="bottom-left", s=0.8, c="black")

    def animate(event):
        nonlocal state, time
        state = rk4_step(state)
        time += dt
        point = position(state)
        bob.pos(point).update_trail()
        rod.points = [origin, point]
        clock.text(f"Time: {time:.1f} seconds")
        plt.render()

    def on_key(event):
        if event.keypress == "t":
            bob.trail.toggle()
        elif event.keypress == "c":
            bob.trail_points = [bob.pos()] * bob.trail.npoints
            bob.update_trail()
        else:
            return
        plt.render()

    plt = Plotter(size=(1024, 768), bg="white", title="Spherical pendulum")
    plt.add_callback("timer", animate)
    plt.add_callback("key press", on_key)
    plt.timer_callback("start", dt=round(1000 / 60))
    camera = dict(pos=(0, -21, 4), focal_point=(0, 0, -2), viewup=(0, 0, 1))
    plt.show(pivot, rod, bob, axes, clock, help_text, camera=camera).close()


if __name__ == "__main__":
    main()
