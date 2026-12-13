# Pipeline and outputs

Each reconstruction starts with [calibrated observations](CONFIG.md#input-formats).
Each candidate gets an independent editable USD file. The controller reads the
selected revision from a model review after rendering.

## From images to a reviewed revision

1. **Prepare observations.** For raw media, `aha3d prep` estimates cameras and
   reference points with Pi3X. Its processed images are for inference. At
   reconstruction time the CLI decodes the original frames in camera order.
   Precalibrated frames enter the same input loader directly.
2. **Choose evidence.** The controller samples up to five slots across the
   sequence. It reduces large images to at most 960 pixels on the long side
   and adjusts each calibrated matrix for the actual raster. Aligned Pi3X
   samples, when available, supply median world positions and depth percentiles
   in a 6 × 4 grid per view. Empty cells indicate missing measurements.
3. **Propose the room.** The geometry model receives the photos, cameras,
   measurements and requested scope. The controller validates structured JSON
   for the room, furniture, approximate surface finishes and lights. Only
   supported [scene records](ISAAC_SCENE.md) can enter the author.
4. **Author and render.** A standalone headless Isaac Sim process builds each
   candidate on a fresh stage and saves its root layer. For capture, a
   temporary centered camera and an overscan raster preserve the calibrated
   field of view. The worker resamples RTX RGB to the requested image size.
   The saved USD retains the calibrated cameras.
5. **Review geometry.** Each sheet shows the photo, render and twice their
   absolute RGB difference. The model reviews the new candidate alongside
   the best previously selected one. It can stop early or propose a complete
   replacement scene within the refinement limit. Normalized RGB mean absolute
   error (`rgb_mae`) provides context. The model makes the selection.
6. **Review appearance.** When enabled, a separate model conversation proposes
   one linear base color, roughness and metallic value per object and a new
   light rig. Object identities and geometry stay fixed. After another render,
   the reviewer can keep the earlier geometry revision.

With one refinement and appearance enabled, the controller renders at most
three revisions. Local rendering starts Kit for each revision; [Modal](SETUP.md#render-on-modal)
reuses one Kit process within a shared sandbox lifetime. Model calls include
both proposals and reviews, with possible additional correction attempts.

## Read the result

On success `aha3d run` prints a JSON object with `status` set to `ok` and
writes it to `<out>/isaac/result.json`. Use its `scene` field to open the
selected USD. The greatest revision number may belong to a rejected proposal.

| Path under `<out>/isaac/` | Contents |
| --- | --- |
| `result.json` | Selected `revision`, `scene`, `evidence`, `geometry_revision`, observation path and revision history |
| `observations.json` and `source/` | Sampled cameras, source frame IDs, optional probes and resized photos |
| `geometry_decisions/` and optional `appearance_decisions/` | Model decision records, usage and review explanations |
| `r001/proposal.json` and `r001/scene.usda` | First complete proposal and its editable stage |
| `r001/view_<slot>.png` and `r001/comparison_<slot>.png` | RTX output and labeled three-panel comparison |
| `r001/evidence.json` | Per-view paths and RGB errors |
| `r001/kit_request.json`, `r001/kit_receipt.json` and `r001/kit.log` | Local worker inputs, output inventory and diagnostics. Modal downloads the scene and renders; on failure it may also save `kit.log`. |

Inspect alignment across views, scale, support and openings. Pi3X estimates
absolute scale and floor level. Verify dimensions independently for any use
that depends on measurements. The USD describes a static visual reconstruction.
Check collisions, dynamics and other simulation properties separately.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Unresolved `ISAAC_PYTHON` or missing executable | Check the profile and environment in the shell that launches `aha3d`. Run `aha3d check-config --runtime configs/runtime.local.json`. |
| Source mismatch, invalid raster or camera order | Check the original media, image sizes, `source_frame` IDs and [camera conventions](CONFIG.md#calibrated-frames). Keep each bundle with its own inputs. |
| Model unavailable or rejected decision | Check `codex login status`, the selected model ID and the stage's decision records. |
| Local Kit timeout, missing image or invalid receipt | Read the revision's `kit.log`. Check GPU index and driver compatibility. Use the [local synthetic smoke](SETUP.md#synthetic-kit-smoke) to isolate the renderer. |
| Modal render fails or runs out of time | Keep the partial run and inspect `kit.log` if available. Check the [Modal time and approval rules](SETUP.md#render-on-modal) before any retry. |
| Existing output or partial run | Retain it for diagnostics. Retry with a fresh `--out`. A saved candidate alone does not establish a successful review. |
