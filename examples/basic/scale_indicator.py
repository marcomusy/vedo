"""Zoom in either panel or resize the window to update the scale bars."""

from vedo import Plotter, Sphere, settings

settings.use_parallel_projection = True
plt = Plotter(shape=(1, 2), size=(1000, 500), sharecam=False)

# Both views show the same 10 mm sphere at different magnifications.
sphere = Sphere(r=5).c("teal").lighting("glossy")
for i, zoom in enumerate((0.7, 1.3)):
    plt.at(i)
    # length=3 spans 30% of this viewport's width.
    plt.add_scale_indicator(pos=(0.05, 0.05), length=3, units="mm")
    plt.show(sphere, "Diameter 10 mm", zoom=zoom, interactive=False)

plt.interactive().close()
