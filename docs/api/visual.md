# vedo.visual

::: vedo.visual.runtime
    options:
      show_root_heading: true
      show_root_full_path: false
      members:
        - CommonVisual
        - PointsVisual
        - VolumeVisual
        - MeshVisual
        - ImageVisual
        - Actor2D
        - Actor3DHelper
        - LightKit

## Inherited visual methods

`PointsVisual` and `MeshVisual` inherit methods such as `caption()` and
`flagpole()` from the mixins below. `MeshVisual` also inherits `texture()`.

::: vedo.visual.mixins
    options:
      heading_level: 3
      show_root_heading: true
      show_root_full_path: false
      members:
        - PointsVisualEffectsMixin
        - PointsVisualAnnotationsMixin
        - MeshVisualTextureMixin
