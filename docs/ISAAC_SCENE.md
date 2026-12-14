# Native Isaac scene authoring

Call `aha3d.isaac.scene.author(stage, scene, views)` on an empty, live OpenUSD
stage in Kit. It returns `{slot: camera_prim_path}`; the caller sets render
rasters and saves the stage. Importing the module on the host does not import
`pxr`. Inside Kit it uses the runtime's OpenUSD schemas, not a separately
installed USD package or an intermediate Blender scene.

The stage is Z-up in metres. `/World` is the default prim. Objects, lights,
material networks and cameras are editable under `/World/Objects`,
`/World/Lights`, `/World/Looks` and `/World/Cameras`, respectively. The author
creates only native prims and local material bindings, with no external assets
or references.

## Scene payload

`scene` is a complete JSON object with nonempty `objects` and `lights` arrays:

| Record | Required fields | Optional fields (defaults) |
| --- | --- | --- |
| Box, sphere, cylinder | `id`, `shape` (`box`, `sphere`, `cylinder`), `center`, `size` | `rotation` `[0,0,0]`, `color` `[0.5,0.5,0.5]`, `roughness` `0.6`, `metallic` `0` |
| Mesh | Same as other objects, `shape: "mesh"`, plus `vertices`, `faces` | Same as other objects |
| Dome light | `id`, `type: "dome"`, `intensity` | `center` `[0,0,0]`, `rotation` `[0,0,0]`, `color` `[1,1,1]` |
| Sphere light | `id`, `type: "sphere"`, `intensity`, `center` | `rotation` `[0,0,0]`, `color` `[1,1,1]`, `radius` `0.1` m |
| Rect light | `id`, `type: "rect"`, `intensity`, `center` | `rotation` `[0,0,0]`, `color` `[1,1,1]`, `width` and `height` `1` m each |

Use stable IDs matching `[A-Za-z_][A-Za-z0-9_]*`, unique within each array.
`center` is XYZ in metres and `rotation` is XYZ Euler angles in degrees. Object
`size` is positive full XYZ extent: it scales a centered local unit shape before
rotation and translation. Cylinders run along local Z; rect lights emit along
local -Z. Mesh vertices are XYZ vectors in `[-0.5,0.5]` before scaling, and faces
are polygons of three or more distinct zero-based vertex indices. Meshes have
no subdivision. Colors are linear RGB; each channel, roughness and metallic
are in `[0,1]`. Light intensity is a nonnegative USD intensity; light dimensions
are strictly positive. Unknown fields, malformed values, duplicates, non-finite
numbers, and transforms or rotated/translated bounds outside RTX's float range
raise `ValueError` before the stage is changed.

## Camera calibration

Each view has a unique nonnegative integer `slot`, positive integer `width`
and `height`, `K = [[fx,0,cx],[0,fy,cy],[0,0,1]]`, and rigid 4×4 `c2w`.
On the host, call `aha3d.isaac.scene.validate_view(view, label="view")`
before sending observations to a model. This uses only the Python standard
library and raises `ValueError` on unsupported calibration. Both off-diagonal
skew terms must be zero and the last rows of `K` and `c2w` must be exactly
`[0,0,1]` and `[0,0,0,1]`. The author uses the same function to obtain the
slot, row-major USD transform and filmback. The host may ignore its return value.

The authored camera is `/World/Cameras/view_<slot>`. The input camera axes
are OpenCV right/down/forward. Multiply the input column-vector pose by
`diag(1,-1,-1,1)` on the right to get the USD right/up/back convention, then
transpose for Gf's row-vector matrix.

USD focal length and aperture are measured in tenths of one stage unit. For
any fixed focal length `f` (this author uses `0.5`, or 50 mm) and raster `w × h`,
author the following filmback:

| USD attribute | Value |
| --- | --- |
| `horizontalAperture` | `f * w / fx` |
| `verticalAperture` | `f * h / fy` |
| `horizontalApertureOffset` | `f * (w/2 - (cx + 0.5)) / fx` |
| `verticalApertureOffset` | `f * ((cy + 0.5) - h/2) / fy` |

OpenCV uses integer indices at pixel centers, whereas USD's frustum spans
raster edges. The half-pixel offsets convert the principal point to edge
coordinates; the signs account for a top-left raster and USD's upward camera Y.
After projecting at `w × h`, subtract `0.5` from each edge coordinate to recover
OpenCV pixel indices `(fx * X/Z + cx, fy * Y/Z + cy)` for an OpenCV camera-space
point `(X,Y,Z)`.
Do not conform filmback to the raster aspect ratio: that can change one focal
length. If RTX cannot use the calibrated filmback directly, render via a
transient centered camera and resample to the requested raster, leaving the
original calibrated cameras in the saved scene. The view records supply raster
sizes; those sizes are not properties of the camera schema.

CPU verification (a test environment with `pytest` and `usd-core`) uses a real
save/reopen and projects known pixel centers with the reopened Gf frustum for
a rotated camera with unequal focal lengths and an off-center principal point:

```sh
PYTHONPATH=src python -m pytest -q tests/test_isaac_scene.py
```

This does not test the separate Kit/RTX render path.

## Add a robot from URDF

For a known robot, reconstruct the surroundings first. Capture the bench
with the arm removed if possible. In `geometry.task_instructions`, ask for
the work surface, fixtures and parts and explicitly exclude the robot.
Use the [selected USD](PIPELINE.md#read-the-result) as the environment.

1. In a separate Isaac Sim 6.2 stage, choose **File → Import** and select
   the complete URDF, including the gripper. In the
   [URDF importer](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/importer_exporter/ext_isaacsim_asset_importer_urdf.html),
   resolve `package://` meshes with **ROS Package List**, choose **Base Type → Fixed**
   for a bolted arm and set **USD Output** to a fresh directory. Leave
   **Collision From Visuals** off when the URDF supplies collision shapes.
2. Check the exported robot's default prim, base origin and joint pose.
   Both stages must be Z-up in metres. The robot's links must inherit the
   mount transform. Measure the mounting point in the scene's `/World` frame.
3. From the repository root, use a **host** Python environment. Keep
   `usd-core` out of Isaac's Python. Replace these paths and example coordinates
   with your own.

```bash
python -m pip install usd-core
python tools/isaac/compose_robot.py \
    --scene runs/bench/scene.usda --robot data/panda/panda.usd \
    --out runs/assembly/bench-with-panda.usda \
    --xyz -0.35 0.10 0.82 --yaw-deg 90
```

Open the new layer in a USD viewer. It includes the environment as a sublayer,
so all original camera paths still work. Edit `/World/Robot` to translate the
mount in metres or rotate it around +Z in degrees. Its child `Model` references
the robot's default prim and retains the imported transforms and joints.
Keep the source layers, meshes and textures with the assembly in the same
relative layout. The command leaves both inputs untouched and refuses to
overwrite an output. Check clearances, joint limits, anchoring and contacts
in simulation before relying on any motion. The helper only places the asset.
