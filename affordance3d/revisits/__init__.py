"""Two visits of the same simulated kitchen with the scene changed in between (stage 1a, issue AFFO-28).

The RoboCasa365 kitchens are built read-only from another project's install; only `robocasa_scene` imports RoboCasa
and only `generate` runs it. Everything else (the change plan, the camera route, the manifest and its checks, the
spot-check figure) is plain Python and is tested in the project environment.

Conventions, used everywhere in this package and written into every pair's meta.json:
- theta is the joint coordinate of a part: radians for revolute joints, metres for prismatic ones. The part's pose at
  theta is its pose at theta = 0 rotated by theta about `axis_world` through `pivot_world` (right-hand rule), or
  translated by theta * `axis_world`. RoboCasa's doors and drawers are closed at theta = 0.
- camera poses are camera-to-world 4x4 matrices with OpenCV axes (x right, y down, z forward); pixel (u, v) =
  (column, row) with integer pixel centres, as in `affordance3d/geometry.py`.
- depth is planar depth (along the camera z axis) in millimetres in a uint16 PNG; 0 means no surface.
"""
