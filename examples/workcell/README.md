# Robot workcell

[Download the stage](scene.usda?raw=1) · [Front input](front.png) · [Oblique input](oblique.png) · [Camera calibration](cameras.json) · [Run file](run.json)

Open [`scene.usda`](scene.usda) in Isaac Sim or a USD viewer. Choose
`/World/Cameras/view_0` for the front view or `/World/Cameras/view_1` for
the oblique view. Both cameras look at the same set of 111 objects.
The stage contains its own geometry, materials and 16 lights. It requires
no external models or texture files.

## Move the orange block

The orange block under the gripper fits in the back-left pocket. A single
transform moves its center to that pocket, with the bottom face level with
the pocket floor. This is a direct edit of a static scene.

<table>
  <tr><th width="50%">Before</th><th width="50%">After the edit</th></tr>
  <tr>
    <td><a href="render-oblique.png"><img alt="Orange block directly below the open fingers" src="render-oblique.png" width="100%"></a></td>
    <td><a href="block-in-tray.png"><img alt="Same camera with the orange block in the back-left pocket" src="block-in-tray.png" width="100%"></a></td>
  </tr>
</table>

Run this from the checkout root in a fresh **host** Python environment.
Isaac Sim ships its own USD bindings. Keep `usd-core` out of Isaac's Python.

```bash
python -m pip install usd-core
mkdir -p runs
python - <<'PY'
from pxr import Gf, Usd

stage = Usd.Stage.Open("examples/workcell/scene.usda")
block = stage.GetPrimAtPath("/World/Objects/Part_Pick_Amber")
block.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.159, -0.010, 0.027))
stage.GetRootLayer().Export("runs/block-in-tray.usda")
PY
```

Open `runs/block-in-tray.usda` in the same camera. The original stage stays intact.
The coordinates above are specific to this scene. The tabletop lies at
`Z = 0` and one stage unit represents one estimated metre.

## How the example was built

1. **Images.** OpenAI image generation produced two original 1536 × 1024
   views of a fictional robot workbench. The [manifest](manifest.json) pairs the
   images with frame IDs 0 and 1. Small details vary between views.
2. **Cameras.** Pi3X estimates from a local CPU adaptation informed the
   intrinsics. With no visible floor, the tabletop defines the reference
   plane. Corresponding points on the arm, blocks, tray and table constrain
   the second camera. These are fitted poses and approximate dimensions.
3. **Reconstruction.** The AHA-3D controller validated geometry proposals
   and reviews from an active Codex session through a custom adapter. The
   agents used geometry scripts to fit parts to the two images. A minimal
   Isaac Sim 6.2 Kit session authored each USD stage. A geometry revision
   preceded the final material and lighting pass.
4. **Preview.** A separate CPU renderer read the saved stages and rendered
   the comparisons in Blender Cycles at 960 × 640. Lighting is approximate
   and can look different in RTX. The [animated header](hero.webp) moves
   a camera around the final geometry. The arm stays fixed throughout.

### Image agreement

The table reports mean absolute RGB error on a 0–1 scale. Each pixel
channel contributes equally. Lower values indicate closer color agreement.

| Revision | Front | Oblique |
| --- | ---: | ---: |
| Initial | 0.1508 | 0.1421 |
| Geometry | 0.1115 | 0.1183 |
| Final | 0.1010 | 0.1086 |

Mean error fell from 0.1464 to 0.1048 across the two views. Both views
guided the fit, so this measures agreement with the inputs. It tells us
little about hidden surfaces or absolute scale.
The window, metal reflections and peripheral details remain approximate.
The scene has no simulated joints or collision model. Grasp success,
stability and physical accuracy remain untested.

## Run a new reconstruction

From the checkout root, [install the host CLI](../../docs/SETUP.md#install-the-host-cli).
The [included configuration](run.json) consumes the fitted cameras and images
directly. These commands check the configuration and input paths, then
print the plan without starting a model or GPU.

```bash
aha3d check-config --modal --config examples/workcell/run.json
aha3d run --modal --config examples/workcell/run.json --dry-run
```

For a live reconstruction, authenticate the Codex CLI, choose
[models available to your account](../../docs/CONFIG.md#reconstruction-settings)
and review data sharing and charges. The standard CLI uses `codex app-server`
and Isaac RTX. The example's custom decision adapter and CPU preview are
outside the CLI. Expect a new reconstruction with different details.

After [configuring local Isaac Sim](../../docs/SETUP.md#configure-the-machine),
use the following commands with a fresh `runs/workcell` output directory.
The last command starts the live run.

```bash
aha3d check-config --config examples/workcell/run.json
aha3d run --config examples/workcell/run.json --dry-run
aha3d run --config examples/workcell/run.json
```

For a remote GPU, follow the [Modal instructions](../../docs/SETUP.md#render-on-modal)
with `examples/workcell/run.json` as the config. Obtain owner approval before
any paid invocation. On success, find the selected stage and comparisons in
[`runs/workcell/isaac/result.json`](../../docs/PIPELINE.md#read-the-result).
Pass a fresh `--out` path on subsequent runs.
