# From video or photos to Isaac Sim

Reconstruct a room, workstation or other scene from a video, a single photo
or a set of calibrated images. The output is an editable OpenUSD scene for
NVIDIA Isaac Sim. The tool compares renders with the original views to
refine geometry, materials and lighting.

## Assembly bench

We used 25 calibrated photos from [CESI LINEACT](https://doi.org/10.5281/zenodo.20830059)
to reconstruct the bench and its contents. Each row pairs a photo with
a render from the same camera. The last column shows the absolute RGB
difference at twice its intensity.

![Three views of the workbench, each with the original photo, the reconstructed scene and the RGB difference](examples/assembly-bench/comparison.jpg)

The background stands out in the difference images because we left the
rest of the lab out of the scene.

### Geometry

For a separate check, we compared meshes from two depth frames with the
reconstructed geometry. The worktop matches more closely than the edges
of the shelf and the bins.

![Two views comparing the depth mesh, untextured scene geometry and absolute depth difference](examples/assembly-bench/geometry.jpg)

The depth difference after alignment ranges from purple (0 cm) through
green (5 cm) to yellow (10 cm or more). Gray means no comparison was possible.

Isaac Sim 6.2 wrote the scene. We rendered these previews with Blender
Cycles on CPU. [Method, measurements and image credits](examples/assembly-bench/)

## Using the scene

Open the USD in Isaac Sim to move objects, change materials or add cameras.
For example, we [added a Franka Panda from its URDF](docs/ISAAC_SCENE.md#add-a-robot-from-urdf)
after reconstructing the bench. You could use this setup to define a
manipulation task and train a policy in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/).

<img src="examples/assembly-bench/robot.jpg" width="480" alt="The reconstructed bench with a Franka Panda mounted on the right, gripper above the wheel">

## Run a reconstruction

Follow the [setup guide](docs/SETUP.md) to install the CLI, configure Isaac Sim
and create `runs/my_room/run.json`. For video, configure [Pi3X](docs/SETUP.md#optional-pi3x-preparation)
and run these commands from the repository root.

```bash
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
```

For one photo, replace `--video data/my_room.mp4` with `--image data/my_room.jpg`.
For [calibrated photos](docs/CONFIG.md#calibrated-frames), skip `prep` and
specify the frames and camera matrices in the run file.

Video preparation uses a GPU. The dry run prints the reconstruction plan.
The next command starts the live run and sends selected images, camera
data and comparisons to the configured model. [Review requirements and costs](docs/SETUP.md#validate-and-reconstruct)
before starting.

```bash
aha3d run --config runs/my_room/run.json
```

Open the file named by `scene` in
[`runs/my_room/isaac/result.json`](docs/PIPELINE.md#read-the-result).
The `evidence` field points to the image comparisons.

## Current limits

Hidden surfaces and scale are estimates. The output is a static scene.
Check collisions, mass and friction before using it for training.
Automated physics checks for contact and stability under gravity are planned.

[Documentation](docs/index.md) · [Run on Modal](docs/SETUP.md#render-on-modal) ·
[License](LICENSE) · [Notices](NOTICE) · [Third-party terms](THIRD_PARTY.md)

Inspired by [AHa-3D](https://github.com/KevinXu02/aha-3d) by Congrong Xu,
Siyuan Bian and Jun Gao.
