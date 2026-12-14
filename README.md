<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="examples/workcell/hero-still.jpg">
    <img alt="AHA-3D for Isaac Sim 6.2 · From RGB images to editable OpenUSD scenes. A camera moves around a reconstructed robot workcell." src="examples/workcell/hero.webp" width="100%">
  </picture>
</p>

<p align="center">
  <a href="examples/workcell/scene.usda?raw=1"><strong>Download the USD</strong></a> &nbsp; · &nbsp;
  <a href="examples/workcell/">Explore the workcell</a> &nbsp; · &nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp; · &nbsp;
  <a href="docs/SETUP.md#render-on-modal">Run on Modal</a> &nbsp; · &nbsp;
  <a href="docs/index.md">Docs</a>
</p>

**AHA-3D reconstructs an editable 3D scene from photographs or video.**
It builds geometry in NVIDIA Isaac Sim 6.2, renders it from the original
camera positions and uses the differences to refine the scene.
Open the selected `scene.usda` to move a part, change a material or inspect a
new camera angle.

## Two views, one workcell

An open gripper hovers above an orange block. The tray has six recessed
pockets. You can edit each finger, block and pocket independently.

<table>
  <tr><th width="50%">Synthetic input</th><th width="50%">USD render</th></tr>
  <tr>
    <td><a href="examples/workcell/front.png"><img alt="Front input showing the gripper above the rear orange block" src="examples/workcell/front.png" width="100%"></a></td>
    <td><a href="examples/workcell/render-front.png"><img alt="Front render of the fitted arm, four blocks and tray" src="examples/workcell/render-front.png" width="100%"></a></td>
  </tr>
  <tr>
    <td><a href="examples/workcell/oblique.png"><img alt="Oblique input showing the bench, shelf and red button" src="examples/workcell/oblique.png" width="100%"></a></td>
    <td><a href="examples/workcell/render-oblique.png"><img alt="Oblique render from the second camera in the same USD scene" src="examples/workcell/render-oblique.png" width="100%"></a></td>
  </tr>
</table>

**111 editable objects** · **2 fitted cameras** · **16 lights** · **1 self-contained USD file**

The two inputs were generated with AI. AHA-3D used a custom Codex adapter
for this run and authored the stage in Isaac Sim. Blender Cycles rendered the
previews and camera move on the CPU. The arm stays still.
[See how it was built and move the block →](examples/workcell/)

The arm above is a static mock-up. For a known robot, reconstruct the
workstation on its own and [add the robot from its URDF](docs/ISAAC_SCENE.md#add-a-robot-from-urdf)
to keep its links, gripper and joints editable as a separate asset.

## Quickstart

Open [the saved scene](examples/workcell/scene.usda) in Isaac Sim or a USD
viewer to inspect it immediately. To try the CLI, run these commands from
the repository root on Linux with Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

aha3d check-config --modal --config examples/workcell/run.json
aha3d run --modal --config examples/workcell/run.json --dry-run
```

These commands check the configuration and input paths, then print the plan
**offline**. They require no GPU, Modal account or model credentials. The dry
run does not render images.

### Run a reconstruction

| Starting point | What to do |
| --- | --- |
| The included workcell | [Use the fitted cameras and run file](examples/workcell/#run-a-new-reconstruction) |
| Calibrated images | [Provide a frame manifest and camera matrices](docs/CONFIG.md#calibrated-frames) |
| A video or one photo | [Prepare the input with Pi3X](docs/SETUP.md#optional-pi3x-preparation) |
| A prepared Pi3X bundle | [Pair the bundle with its original media](docs/CONFIG.md#prepared-pi3x-bundle) |

Live runs require an authenticated Codex CLI and a licensed Isaac Sim 6.2
environment on [a local RTX GPU](docs/SETUP.md#configure-the-machine) or
[Modal](docs/SETUP.md#render-on-modal). The model receives selected images,
camera data and comparisons. Requests may include local paths. Review data
permissions, model access and costs before launch. Paid Modal runs require
owner approval and `--live`.

## How the review loop works

1. **Build.** A geometry agent proposes objects, materials and lights from
   calibrated views. Isaac Sim authors each validated proposal directly on
   a fresh OpenUSD stage.
2. **Compare.** The standard renderer captures RTX views through the source
   cameras. The agent reviews each photograph, its render and a difference
   image, then revises the geometry or keeps the best candidate.
3. **Refine.** An optional appearance pass adjusts materials and lighting
   with the geometry fixed. The reviewer can keep an earlier revision.

Read the `scene` and `evidence` fields in [`<out>/isaac/result.json`](docs/PIPELINE.md#read-the-result)
to find the selected stage and its comparisons. [Verified runs and scope](docs/SETUP.md#modal-verification)
cover the RTX smoke test and a room reconstruction on Modal.

## Future work · Automated physics checks

Today the review loop checks geometry and appearance. The next step
is to test whether a simulated robot can pick up the orange block and
leave it in a tray pocket.

- **Contact and support** — Detect interpenetration, floating parts and missing collision shapes.
- **Stability** — Check mass, inertia and friction, then let the scene settle under gravity and measure drift.
- **Pick and place** — Add articulated joints and a controller. Repeat the grasp, lift and release, and check that the block stays in the intended pocket.

The current stage has estimated dimensions and no simulated joints or collisions.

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
