#!/usr/bin/env python3
from __future__ import annotations

"""Regression checks for Plotter scene object lookup."""

import numpy as np
import pytest

import vedo.vtkclasses as vtki
from vedo import Arrows, Cone, Cube, Plotter, Sphere, Text2D, settings


def test_plotter_scene_object_lookup() -> None:
    plt = Plotter(offscreen=True)

    pts = np.column_stack(
        [np.linspace(0, 1, 5), np.sqrt(np.linspace(0, 1, 5)), np.zeros(5)]
    )
    arrows = Arrows(pts[:-1], pts[1:])

    sphere = Sphere()
    del sphere.actor.retrieve_object

    plt.add(sphere, arrows)

    pickable_meshes = plt.get_meshes()
    all_meshes = plt.get_meshes(include_non_pickables=True)
    plt.close()

    assert sphere in pickable_meshes
    assert arrows not in pickable_meshes
    assert sphere in all_meshes
    assert arrows in all_meshes


@pytest.mark.parametrize("viewup", [(0, 1, 0), (0, -1, 0), (0.01, 1, 0), (0, 0, 10)])
def test_show_viewup_vector_keeps_the_camera_away_from_the_scene(viewup) -> None:
    plt = Plotter(offscreen=True)
    plt.show(Cube(), viewup=viewup)  # side 1, centered at the origin
    position = np.array(plt.camera.GetPosition())
    plt.close()

    diagonal = np.sqrt(3)
    np.testing.assert_allclose(np.linalg.norm(position), 2 * diagonal, rtol=1e-5)
    # the view direction is perpendicular to viewup
    np.testing.assert_allclose(np.dot(position, viewup), 0, atol=1e-6)


def test_close_before_interactor_initialization(monkeypatch) -> None:
    plt = Plotter()
    interactor = plt.interactor
    assert not interactor.GetInitialized()

    shutdown_calls = []
    monkeypatch.setattr(interactor, "ExitCallback", lambda: shutdown_calls.append("exit"))
    monkeypatch.setattr(interactor, "TerminateApp", lambda: shutdown_calls.append("terminate"))
    plt.close()

    assert shutdown_calls == []
    assert plt.interactor is None
    assert plt.window is None


@pytest.mark.parametrize("deep", [False, True])
def test_clear_only_removes_objects_from_the_requested_renderer(deep) -> None:
    with Plotter(shape=(1, 2), offscreen=True) as plt:
        left, right, shared = Sphere(), Cube(), Text2D("shared")
        plt.add(left, shared, at=0).add(right, shared, at=1)

        assert plt.clear(at=1, deep=deep) is plt
        assert plt.renderer is plt.renderers[0]
        assert plt.renderers[0].HasViewProp(left.actor)
        assert plt.renderers[0].HasViewProp(shared.actor)
        assert not plt.get_actors(at=1, include_non_pickables=True)
        assert plt.objects == [left, shared]
        assert right.rendered_at == set()
        assert shared.rendered_at == {0}
        assert shared.text() == "shared"


def test_clear_removes_text2d_actors() -> None:
    with Plotter(offscreen=True) as plt:
        text = Text2D("hello", pos="top-left")
        plt.add(Sphere(), text)
        assert plt.renderer.GetActors2D().GetNumberOfItems() == 1

        plt.clear()

        assert plt.renderer.GetActors2D().GetNumberOfItems() == 0
        assert text not in plt.objects


@pytest.mark.rendering
def test_animation_renders_the_objects_it_animates() -> None:
    from vedo.applications import Animation

    anim = Animation(video_filename=None, show_progressbar=False)
    anim.window.SetOffScreenRendering(True)  # Animation() has no offscreen argument
    anim.offscreen, anim.interactor = True, None
    cube = Cube().alpha(0)
    anim.fade_in(cube, t=0, duration=0.1)
    anim.play()
    shown = anim.renderer.HasViewProp(cube.actor)
    anim.close()

    assert shown
    assert cube.alpha() == 1


def test_offscreen_close_finalizes_window_once(monkeypatch) -> None:
    plt = Plotter(offscreen=True)
    finalize = plt.window.Finalize
    finalized = []

    def record_finalize():
        finalized.append(True)
        finalize()

    monkeypatch.setattr(plt.window, "Finalize", record_finalize)
    with plt:
        assert plt.interactor is None

    assert plt.close() is plt
    assert finalized == [True]
    assert plt.window is None
    assert plt.camera is None
    assert plt.renderer is None
    assert not plt.renderers


def test_parallel_projection_setting_applies_to_independent_cameras(monkeypatch) -> None:
    monkeypatch.setattr(settings, "use_parallel_projection", True)
    plt = Plotter(shape=(1, 2), sharecam=False, offscreen=True)
    try:
        assert plt.at(0).camera.GetParallelProjection()
        assert plt.at(1).camera.GetParallelProjection()
    finally:
        plt.close()


@pytest.mark.rendering
@pytest.mark.parametrize("shape", [(1, 1), (2, 1)])
@pytest.mark.parametrize("length", [1, 2, 4])
def test_scale_indicator_label_is_the_length_of_its_line(shape, length) -> None:
    plt = Plotter(shape=shape, size=(1000, 600), offscreen=True)
    plt.interactor = vtki.vtkRenderWindowInteractor()
    plt.interactor.SetRenderWindow(plt.window)
    plt.interactor.Initialize()

    try:
        plt.camera.SetParallelProjection(True)
        indicator = plt.add_scale_indicator(length=length)
        plt.camera.SetParallelScale(5)
        plt.window.Render()
        # the line is length/10 of the renderer width, the camera sees
        # 2 * parallel_scale units over the renderer height
        width, height = plt.renderer.GetSize()
        expected = length / 10 * width * (2 * 5 / height)

        append = indicator.GetMapper().GetInputAlgorithm()
        label = append.GetInputAlgorithm(0, 0).GetInputAlgorithm(0, 0)
        assert float(label.GetText()) == pytest.approx(expected, rel=0.01)
    finally:
        plt.close()


@pytest.mark.rendering
@pytest.mark.parametrize("viewport", [(0, 0, 0, 1), (0, 0, 1, 0)])
def test_scale_indicator_recovers_from_collapsed_viewport_and_resizes(viewport) -> None:
    plt = Plotter(size=(800, 400), offscreen=True)
    plt.interactor = vtki.vtkRenderWindowInteractor()
    plt.interactor.SetRenderWindow(plt.window)
    plt.interactor.Initialize()
    try:
        plt.camera.SetParallelProjection(True)
        plt.camera.SetParallelScale(5)
        plt.renderer.SetViewport(*viewport)
        indicator = plt.add_scale_indicator(length=1)
        text_filter = indicator.GetMapper().GetInputAlgorithm().GetInputAlgorithm(0, 0)
        label = text_filter.GetInputAlgorithm(0, 0)

        plt.renderer.SetViewport(0, 0, 1, 1)
        for width, height in [(800, 400), (400, 800), (800, 400)]:
            plt.window.SetSize(width, height)
            plt.window.Render()
            assert float(label.GetText()) == pytest.approx(width / height)
            # One glyph unit should span the same number of pixels on both axes.
            sx, sy, _ = text_filter.GetTransform().GetScale()
            assert sx * width == pytest.approx(sy * height)
    finally:
        plt.close()


@pytest.mark.rendering
def test_plotter_button_registers_actor_and_pick_callback() -> None:
    plt = Plotter(offscreen=True)
    plt.interactor = vtki.vtkRenderWindowInteractor()
    plt.interactor.SetRenderWindow(plt.window)
    plt.interactor.Initialize()
    picked = []

    try:
        button = plt.add_button(lambda actor, event: picked.append((actor, event)))

        assert button in plt.buttons
        assert plt.renderer.HasViewProp(button.actor)
        button.actor.InvokeEvent("PickEvent")
        assert picked == [(button.actor, "PickEvent")]
    finally:
        plt.close()


@pytest.mark.rendering
@pytest.mark.parametrize("default_click", ["on", "off", "removed"])
def test_button_is_pressed_only_once_per_click(default_click) -> None:
    plt = Plotter(size=(400, 300), offscreen=True)
    plt.interactor = vtki.vtkRenderWindowInteractor()
    plt.interactor.SetRenderWindow(plt.window)
    plt.interactor.Initialize()
    if default_click != "off":
        plt._default_click_id = plt.interactor.AddObserver(
            "LeftButtonPressEvent", plt._default_mouseleftclick
        )
    if default_click == "removed":
        plt.remove_callback("LeftButtonPress")
    pressed, clicked = [], []

    try:
        button = plt.add_button(lambda *_: pressed.append(True), pos=(0.5, 0.5))
        plt.add_hover_legend()
        plt.add_callback("LeftButtonPress", clicked.append)
        plt.renderer.ResetCamera()
        plt.window.Render()
        plt.interactor.SetEventInformation(200, 150)

        plt.interactor.MouseMoveEvent()
        assert plt.last_event.object is button
        assert not pressed

        plt.interactor.LeftButtonPressEvent()
        plt.interactor.LeftButtonReleaseEvent()
        assert clicked[0].object is button
        assert len(pressed) == 1
    finally:
        plt.close()


@pytest.mark.rendering
def test_show_adds_global_axes_to_its_own_plotter() -> None:
    plt1 = Plotter(axes=1, offscreen=True)
    plt2 = Plotter(axes=1, offscreen=True)

    try:
        plt1.add(Cone())
        plt2.add(Cone())
        plt1.show()
        plt2.show()

        axes1 = plt1.axes_instances[0]
        axes2 = plt2.axes_instances[0]
        assert axes1 is not None
        assert axes2 is not None
        assert axes1 is not axes2
        assert axes1 in plt1.objects
        assert axes1 not in plt2.objects
    finally:
        plt1.close()
        plt2.close()


@pytest.mark.rendering
def test_pointcolors_item_assignment_is_rendered_every_time() -> None:
    cube = Cube()
    plt = Plotter(offscreen=True, size=(100, 100))
    plt.show(cube)
    try:
        for color in ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]):
            cube.pointcolors[np.arange(cube.npoints)] = color
            plt.render()
            pixel = plt.screenshot(asarray=True)[50, 45]
            assert np.argmax(pixel) == np.argmax(color[:3])
    finally:
        plt.close()
