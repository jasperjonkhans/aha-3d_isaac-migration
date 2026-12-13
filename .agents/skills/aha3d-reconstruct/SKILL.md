---
name: aha3d-reconstruct
description: Configure and run AHA-3D in Isaac Sim 6.2 from a prepared Pi3X bundle, raw video, one photograph, or calibrated frames and cameras. Validate the plan and inspect the selected editable USD.
---

# AHA-3D setup and reconstruction

Use the [setup guide](../../../docs/SETUP.md) and [configuration reference](../../../docs/CONFIG.md).
Work from the checkout root. Keep the repository, inputs, profiles, model
transcripts and outputs private. Preserve all originals and prior runs.

## 1. Check the machine

- Check host Python 3.11+ and `aha3d --help`. Install `python -m pip install -e .`
  in a host virtual environment if needed. Keep host packages and test-only
  `usd-core` out of Isaac's Python.
- Inspect `configs/runtime.local.json`, `ISAAC_PYTHON` and `nvidia-smi`. A live
  run needs Isaac Sim 6.2 on Linux with a supported NVIDIA RTX GPU. Check
  `codex login status` and the user's available vision-capable models for live
  decisions. Never request credentials in chat.
- Reuse an existing profile. For a new one, set the verified Isaac executable,
  GPU index and scene name. Use `aha3d init` without `--force`. An example
  for GPU 0 follows.

```bash
aha3d init --non-interactive --isaac-python "${ISAAC_PYTHON:?Set ISAAC_PYTHON}" --gpu 0 \
  --scaffold-run runs/my_room/run.json
aha3d check-config --runtime configs/runtime.local.json
```

## 2. Choose one input

- **Prepared bundle.** Set `input.pi3x` to the directory containing `inputs.json`
  and `cameras.json`. Verify that the recorded source media is still readable.
- **Raw video or one photograph.** Configure `pi3x.python`, `pi3x.repo` and
  `pi3x.checkpoint` in the runtime profile. Preview with
  `aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x --dry-run`.
  Use `--image` for a still. For an authorized preparation, drop `--dry-run`
  and use the new bundle as above.
- **Calibrated frames.** Replace the entire `input` object with `frames`
  (manifest or directory) and `cameras`. Check image sizes, ordered
  `source_frame` IDs and per-frame calibration. Either input mode may use
  matching `input.reference` samples.

Update the scaffold or copy `configs/run.example.json` into a new room
directory. Set `name`, `out`, `runtime` and `input`. Keep output outside input
trees. Choose fresh paths for new runs, including retries.

## 3. Validate, preview and execute

Use the requested settings consistently in preview and execution. For a small
first run, `--stage geometry --object-coverage main --rounds 0` asks for one
reviewed geometry proposal. The scaffold defaults to all visible objects,
one possible refinement and full appearance. Use `--model` for a shared model
override or set separate geometry and appearance model IDs in JSON.

```bash
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
```

Report unresolved issues and respect the user's scope. A live run uses GPU
time and sends selected photos, calibration, optional measurements and render
comparisons to the configured model. For authorized reconstruction, execute
the previewed command without `--dry-run`. A successful preview alone does
not verify GPU availability, live models or reconstruction quality.

## 4. Report the result

Check exit status and `<out>/isaac/result.json`. For `status=ok`, report the
selected `revision` and `scene`, inspect its `evidence` across views and flag
visible errors or uncertain dimensions. For failures, inspect the decision
records and revision's `kit.log`, preserve the run and state what remains.
See [outputs and troubleshooting](../../../docs/PIPELINE.md).
