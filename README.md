# AHA-3D for Isaac Sim 6.2

Reconstruct an indoor scene from calibrated photographs or video. A geometry
agent proposes the room and furniture. Isaac Sim authors each proposal on a live
OpenUSD stage and renders it with RTX from the source cameras. The agent reviews
the photos beside the renders and selects an editable **`scene.usda`**. An
optional appearance pass can improve the materials and lights.

This private migration builds on [AHA-3D 1.0](https://github.com/KevinXu02/aha-3d)
at [`90ce269`](https://github.com/jasperjonkhans/aha-3d_isaac-migration/commit/90ce2696e90eb328f1f4a5e2c945d3236a8eaa3f).
The native CLI uses Isaac Sim directly. The historical Blender tools operate
outside this workflow.

**Validation status.** All 158 CPU tests passed on Python 3.11–3.14. A separate
[offline Kit check](docs/SETUP.md#cpu-tests) verified live USD editing with
synthetic captures. RTX rendering, Pi3X neural inference and reconstruction
of a real room with a hosted model remain unverified.

## First reconstruction

Use a Linux machine with Python 3.11+, a licensed Isaac Sim 6.2 installation,
a supported NVIDIA RTX GPU and an authenticated `codex` CLI. See
[setup and verification](docs/SETUP.md) for separate host, Kit and optional
Pi3X environments. **A live run uses GPU time and sends selected photos, camera
data and comparison images to the configured model.** Requests may include
absolute paths to those images. Choose a non-sensitive output path and check
data permissions, model access and costs before running.

### 1. Install the host CLI and create a profile

From the checkout root, set `ISAAC_PYTHON` to the absolute path of Isaac's
`python.sh` or its environment Python. Select a GPU index from `nvidia-smi`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aha3d init --non-interactive --isaac-python "${ISAAC_PYTHON:?Set ISAAC_PYTHON}" --gpu 0 \
  --scaffold-run runs/my_room/run.json
```

This creates [a machine profile](configs/runtime.example.json) at
`configs/runtime.local.json` and [a scene configuration](configs/run.example.json)
at `runs/my_room/run.json`. Reuse an existing profile by copying the scene
template and editing `name`, `out` and `input`.

### 2. Choose one input

- **Prepared Pi3X bundle** — The scaffold points to `data/my_room/pi3x`. Keep
  the original media at the path recorded in `inputs.json`.
- **Raw video or one photo** — [Configure Pi3X](docs/SETUP.md#optional-pi3x-preparation)
  and run `aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x`.
  For one photograph, use `--image data/my_room.jpg` in place of `--video data/my_room.mp4`.
- **Calibrated frames** — Replace the entire `input` object with the
  [frames and cameras example](docs/CONFIG.md#calibrated-frames). This path skips Pi3X.

### 3. Check and preview

```bash
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --stage geometry --object-coverage main --rounds 0 --dry-run
```

These commands check configuration and print the plan without launching Kit or
calling a model. To reconstruct the room and major furniture with one reviewed
geometry revision, run the same command without `--dry-run`.

```bash
aha3d run --config runs/my_room/run.json --stage geometry --object-coverage main --rounds 0
```

### 4. Inspect the selected revision

Open the `scene` path in `runs/my_room/isaac/result.json` in Isaac Sim. The
`evidence` list links each source photo, RGB render and comparison image. The
selected revision can be an earlier candidate. Save manual edits to a new file.

To include appearance and allow one geometry refinement, run the scaffold
defaults in a **fresh output directory**. Each run starts from the observations.

```bash
aha3d run --config runs/my_room/run.json --out runs/my_room_full --dry-run
aha3d run --config runs/my_room/run.json --out runs/my_room_full
```

## Guides

- [Setup and verification](docs/SETUP.md) covers installation, CPU tests and the synthetic Kit smoke.
- [Configuration and CLI](docs/CONFIG.md) describes input formats, model settings and command overrides.
- [Pipeline and outputs](docs/PIPELINE.md) explains revision selection and troubleshooting.
- [USD scene contract](docs/ISAAC_SCENE.md) defines geometry, materials, lights and calibrated cameras.
- [Agent-guided setup](docs/AGENT_GUIDE.md) shows how to configure a run with a coding agent.

## Citation

See the [original project](https://kevinxu02.github.io/real2sim-indoor-site/aha3d/)
and [paper](https://arxiv.org/abs/2612.15487). If you use AHA-3D in your research,
please cite the original authors.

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

## License

Project-authored code and skills are licensed under the [Apache License 2.0](LICENSE).
See [DISTRIBUTION.md](DISTRIBUTION.md) for scope and [THIRD_PARTY.md](THIRD_PARTY.md)
for external models, runtimes and dependencies obtained separately.
