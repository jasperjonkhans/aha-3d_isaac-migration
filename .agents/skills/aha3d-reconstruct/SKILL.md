---
name: aha3d-reconstruct
description: Configure and run AHA-3D in Isaac Sim 6.2 from a prepared Pi3X bundle, raw video, one photograph, or calibrated frames and cameras. Validate the plan and inspect the selected editable USD.
---

# AHA-3D setup and reconstruction

Use the [setup guide](../../../docs/SETUP.md) and [configuration reference](../../../docs/CONFIG.md).
Work from the checkout root. Preserve all originals and prior runs. Keep user
captures, local profiles, credentials, model transcripts and run directories
private. For public examples, share only curated synthetic assets with a
documented source and no machine-specific paths.

## 1. Choose a renderer

- Check host Python 3.11+ and `aha3d --help`. Install `python -m pip install -e .`
  in a host virtual environment if needed. Keep host packages and test-only
  `usd-core` out of Isaac's Python.
- Check `codex login status` and the user's available vision-capable models
  for live reconstruction. Never request credentials in chat.
- For [Modal](../../../docs/SETUP.md#render-on-modal), skip the local renderer
  profile and use prepared inputs. Preview offline. Let the owner handle
  authentication and license acceptance, and get explicit approval before
  any paid run.
- For local rendering, inspect `configs/runtime.local.json`, `ISAAC_PYTHON`
  and `nvidia-smi`. Use Isaac Sim 6.2 on Linux and a supported NVIDIA RTX GPU.
  Reuse the local profile or create one with `aha3d init` without `--force`.
  The following example uses GPU 0.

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
directory. Set `name`, `out` and `input`; set `runtime` only if you need to
select a local profile. Keep output outside input trees. Choose fresh paths
for new runs, including retries.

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

For Modal, add `--modal` to both commands and omit `--runtime` and `--gpus`.
Report the proposed `--minutes` limit and model scope. Only after owner
approval and license acceptance, replace `--dry-run` with `--live` and pass
`ACCEPT_EULA=Y` in the environment. Without `--live`, Modal only previews.
For an authorized local run, omit `--dry-run` without adding `--live`.

Report unresolved issues and respect the user's scope. Live reconstruction
uses GPU time and sends selected photos, calibration, optional measurements
and render comparisons to the configured model. A successful preview alone
does not verify GPU availability, live models or reconstruction quality.

## 4. Report the result

Check exit status and `<out>/isaac/result.json`. For `status=ok`, report the
selected `revision` and `scene`, inspect its `evidence` across views and flag
visible errors or uncertain dimensions. For failures, inspect the decision
records and `kit.log` if available, preserve the run and state what remains.
See [outputs and troubleshooting](../../../docs/PIPELINE.md).
