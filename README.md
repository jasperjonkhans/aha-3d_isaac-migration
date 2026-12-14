<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="examples/workcell/panda-hero.jpg">
    <img alt="AHA-3D for Isaac Sim 6.2 and OpenUSD. A Franka Panda mounted on a reconstructed workbench, with its two fingers above an orange block." src="examples/workcell/panda-hero.webp" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="#add-a-franka-panda">Franka&nbsp;Panda</a> &nbsp;·&nbsp;
  <a href="#a-real-assembly-station">Case&nbsp;study</a> &nbsp;·&nbsp;
  <a href="docs/SETUP.md#render-on-modal">Modal</a> &nbsp;·&nbsp;
  <a href="docs/index.md">Docs</a>
</p>

**AHA-3D turns photos or video into editable OpenUSD scenes in NVIDIA Isaac Sim 6.2.**
It renders the scene from the original camera angles and compares the results
with selected images to refine geometry, materials and lighting.

**Already have the robot's URDF?** Reconstruct the workbench, fixtures and
parts first. Mount the robot as a separate USD reference so you can move
the base, adjust the gripper or swap arms without rebuilding the scene.

<table>
  <tr><th width="50%">Bench only</th><th width="50%">With Panda</th></tr>
  <tr>
    <td><a href="examples/workcell/bench.jpg"><img alt="Workbench with four blocks on a dark mat, a six-pocket tray and a clear mounting area on the left" src="examples/workcell/bench.jpg" width="100%"></a></td>
    <td><a href="examples/workcell/bench-panda.jpg"><img alt="The same camera shows a Franka Panda on the left with its two-finger gripper over the rear orange block" src="examples/workcell/bench-panda.jpg" width="100%"></a></td>
  </tr>
</table>

Both renders use the front camera of the [synthetic workcell](examples/workcell/).
All **58 workbench object groups** stay in place. In this static pose the
Panda's fingers hover **54 mm** above the orange block.

## A real assembly station

The [CESI LINEACT dataset](https://zenodo.org/records/20830059) shows a
bench with a Mecanum wheel and no robot mounted on it. We reconstructed
the station from **25 calibrated photos** in `WORKSTATION_PT`, then added
the Panda from its URDF with the gripper above the wheel.

| Check | Result |
| --- | --- |
| Structure | 119 editable object groups in OpenUSD |
| Alignment | Five views during reconstruction, then three more side views with the geometry held fixed |
| Coverage | 71 camera positions span 87° around the wheel. The back and underside remain estimates. |

<details>
<summary>How we ran the reconstruction and where to find the photos</summary>

This local run used the AHA-3D controller with a custom Codex adapter and
Python scripts for parametric modeling. Isaac Sim 6.2 Kit wrote the stage.
Blender Cycles rendered the previews on CPU. The standard CLI uses RTX.

The captures and reconstruction stay outside this repository.
[Sunil Choudhary et al., CESI LINEACT (2026)](https://doi.org/10.5281/zenodo.20830059)
describe their [capture setup](https://dataset-tools-dca5ac.gitlab.io/#dataset).
Zenodo lists CC BY 4.0. The [authors' toolkit](https://gitlab.com/lineact-valo/fusion_project/dataset_tools/-/blob/main/README.md#license)
limits use to academic research. Confirm the terms with the authors before reuse.

</details>

## Quickstart

**Inspect the saved scene.** Open [`bench.usda`](examples/workcell/bench.usda)
in Isaac Sim or a USD viewer. Keep [`scene.usda`](examples/workcell/scene.usda)
beside it. The new layer hides the original mock arm and gripper. Choose
`/World/Cameras/view_0` for the front view above.

**Preview a new reconstruction.** Run these commands from the repository
root on Linux with Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

aha3d check-config --modal --config examples/workcell/bench.json
aha3d run --modal --config examples/workcell/bench.json --dry-run
```

This checks the inputs and prints the plan **offline**, without a GPU,
Modal account or model credentials. [`bench.json`](examples/workcell/bench.json)
uses two AI-generated views and asks the agent to exclude the arm, base
and gripper.

## Add a Franka Panda

1. Get the [Panda URDF and meshes](https://github.com/Gepetto/example-robot-data/tree/8f5f4206ef32a3604d3c8f615e11e0c5554fc2dd/robots/panda_description).
   [Import the arm and hand](docs/ISAAC_SCENE.md#add-a-robot-from-urdf) into
   a separate USD stage with a fixed base at the origin, metres, Z-up and
   a default prim. Save as `data/panda/panda.usd` or adjust the path below.
2. Run the following in the **host** environment from the quickstart.
   Keep `usd-core` out of Isaac Sim's Python.

```bash
python -m pip install usd-core
python tools/isaac/compose_robot.py \
  --scene examples/workcell/bench.usda \
  --robot data/panda/panda.usd \
  --out runs/bench-with-panda.usda \
  --xyz -0.338 0.045 0.0002525 --yaw-deg 90
```

Open `runs/bench-with-panda.usda`. The command places the base at
`/World/Robot` and keeps the imported joints and pose under
`/World/Robot/Model`. Keep both source files and their assets in the same
relative locations. Use a fresh output path for each assembly.

<details>
<summary>Match the illustrated pose · joint values and image credits</summary>

For the pose above, set `panda_joint1` through `panda_joint7` in order
(in radians) and open each finger by 0.033 m. The second finger follows
the first in the URDF. Check how your importer handles mimic joints.

```text
0.782388714  -0.449346836  -2.247741865  -2.353061145  2.493436050  3.736999688  -0.171467462
```

The [original Panda model](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description),
© 2023 Franka Robotics GmbH, is licensed under Apache 2.0. We converted
the expanded URDF with Newton's URDF converter 0.4.0 and OpenUSD Exchange
3.1.0, posed the joints and rendered the assembly in Blender Cycles 4.3 on
CPU with studio lighting. The banner hides the rear fixtures and moves
the camera around the stationary robot.

</details>

## Reconstruct your own workcell

| Input | Start here |
| --- | --- |
| Calibrated photos | [Provide the frames and camera matrices](docs/CONFIG.md#calibrated-frames) |
| A video or one photo | [Prepare the input with Pi3X](docs/SETUP.md#optional-pi3x-preparation) |
| A Pi3X bundle | [Pair the bundle with its original media](docs/CONFIG.md#prepared-pi3x-bundle) |

Capture the station with the arm removed when possible. In
[`geometry.task_instructions`](examples/workcell/bench.json), specify which parts
to model and exclude the robot. Measure your own mounting point in metres
relative to `/World`. The coordinates above apply only to the sample bench.

Live runs require an authenticated Codex CLI and licensed Isaac Sim 6.2 on
[a local RTX GPU](docs/SETUP.md#configure-the-machine) or
[Modal](docs/SETUP.md#render-on-modal). The model receives selected images,
camera data and comparisons. Requests may include local paths. Review data
permissions and costs first. Paid Modal runs require owner approval and
`--live`.

Read `scene` and `evidence` in [`<out>/isaac/result.json`](docs/PIPELINE.md#read-the-result)
to find the selected stage and comparisons. Pass that stage to `--scene`
when mounting your robot. [Verified Modal runs](docs/SETUP.md#modal-verification)
cover the RTX smoke test and a room reconstruction.

<details>
<summary>How the review loop works</summary>

1. **Build.** A geometry agent proposes objects, materials and lights.
   Isaac Sim authors each validated proposal on a fresh USD stage.
2. **Compare.** The agent checks up to five selected photos against RTX renders
   from the same cameras and inspects the difference images. It can revise
   the geometry or keep the best candidate.
3. **Refine.** An optional appearance pass adjusts materials and lighting
   with the geometry fixed. The reviewer can keep an earlier revision.

</details>

## Future work · Automated physics checks

The review loop checks geometry and appearance today. Next we want to
test whether the Panda can lift the orange block and leave it in a tray
pocket in simulation.

- **Contact and support** — Flag missing collision shapes, interpenetration and floating parts.
- **Stability** — Check mass, inertia and friction, then measure drift as the scene settles under gravity.
- **Pick and place** — Run repeated grasps, lifts and releases with a controller. Check that the block stays in the intended pocket after the gripper withdraws.

## Documentation

[Setup and verification](docs/SETUP.md) · [CLI and configuration](docs/CONFIG.md) ·
[Pipeline and outputs](docs/PIPELINE.md) · [USD scene contract](docs/ISAAC_SCENE.md) ·
[Agent guide](docs/AGENT_GUIDE.md)

## Credits and license

This project adapts [AHa-3D](https://github.com/KevinXu02/aha-3d) by
Congrong Xu, Siyuan Bian and Jun Gao for Isaac Sim.
[Project page](https://kevinxu02.github.io/real2sim-indoor-site/aha3d/) ·
[Paper](https://arxiv.org/abs/2612.15487) ·
[Upstream baseline](https://github.com/jasperjonkhans/aha-3d_isaac-migration/commit/90ce2696e90eb328f1f4a5e2c945d3236a8eaa3f)

<details>
<summary>Cite the original research</summary>

```bibtex
@misc{xu2026aha3d3dbasedfeedbackrefinement,
      title={AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim},
      author={Congrong Xu and Siyuan Bian and Jun Gao},
      year={2026},
      eprint={2612.15487},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.15487},
}
```

</details>

Project-authored code and assets are available under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE), [distribution terms](DISTRIBUTION.md) and
[third-party requirements](THIRD_PARTY.md) for attribution and separate licenses.
