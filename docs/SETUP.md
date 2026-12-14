# Setup and verification

Run the following commands from the checkout root in Bash on Linux. Keep
the host CLI, Isaac Sim and any Pi3X environment separate.

| Environment | What to install | Used for |
| --- | --- | --- |
| Host | Python 3.11+ and this package | CLI, image decoding, model decisions, comparisons |
| Isaac Sim | NVIDIA Isaac Sim 6.2 with Kit, RTX, Replicator and its own OpenUSD bindings (or [use Modal](#render-on-modal)) | Authoring and rendering a scene revision |
| Pi3X (optional) | Upstream Pi3, CUDA PyTorch, dependencies and local checkpoint | Preparing a raw video or one photograph |
| Host tests (optional) | `pytest` and `usd-core` in the host or a dedicated test environment | CPU checks with real OpenUSD files |

## Install the host CLI

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aha3d --help
```

The base install includes NumPy, Pillow and headless OpenCV. Reconstruction
also invokes an authenticated [Codex CLI](https://developers.openai.com/codex/cli/)
on `PATH` via `codex app-server`. Check `codex --version` and `codex login status`.
Use `codex login` if necessary. Pick vision-capable model IDs available to
your account in [the run file](CONFIG.md#reconstruction-settings).

## Configure the machine

For local rendering, follow NVIDIA's [Isaac Sim 6.2 workstation instructions](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html)
and [GPU and driver requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html).
The renderer needs RT cores. A CUDA device such as an A100 or H100 cannot run
this RTX path. Check the license terms and verify the installation independently.

Export `ISAAC_PYTHON` with the absolute path of the executable `python.sh` in that
installation or the Python executable in a self-contained Isaac Sim 6.2
environment. Keep `usd-core` **out of Isaac's Python**. Use the physical GPU
index reported by `nvidia-smi`. Replace `0` below when needed.

```bash
nvidia-smi --query-gpu=index,name,driver_version --format=csv
test -x "${ISAAC_PYTHON:?Set ISAAC_PYTHON}"
aha3d init --non-interactive --isaac-python "$ISAAC_PYTHON" --gpu 0 \
  --scaffold-run runs/my_room/run.json
aha3d check-config --runtime configs/runtime.local.json
```

`aha3d init` without `--non-interactive` also prompts for optional Pi3X
settings. Reuse an existing `configs/runtime.local.json`. For a second room,
copy `configs/run.example.json` into a new run directory and update `name`,
`out` and `input`. The profile, `data/`, `runs/`, `third_party/` and `.runtime/`
are git-ignored in this checkout.

## Optional Pi3X preparation

Skip this section for a [prepared bundle or calibrated observations](CONFIG.md#input-formats).
For one continuous video shot or a single photograph, install
[Pi3](https://github.com/yyfz/Pi3) and its inference dependencies in a dedicated
CUDA-enabled PyTorch environment. Review the [Pi3X model terms](https://huggingface.co/yyfz233/Pi3X)
and obtain `model.safetensors` separately. The adapter needs a checkout
containing `pi3/models/pi3x.py` and uses OpenCV, Pillow, NumPy and safetensors.

Export `PI3X_PYTHON`, `PI3X_REPO` and `PI3X_CHECKPOINT` to the interpreter,
checkout and weights file. Add this `pi3x` field to the existing profile,
or set these variables before running `aha3d init`.

```json
{
  "schema_version": 1,
  "isaac_python": "${ISAAC_PYTHON}",
  "gpu": 0,
  "pi3x": {
    "python": "${PI3X_PYTHON}",
    "repo": "${PI3X_REPO}",
    "checkpoint": "${PI3X_CHECKPOINT}"
  }
}
```

Preview the command, then run preparation into a new directory. This step
uses the Pi3X GPU environment independently of Isaac and Codex.

```bash
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x --dry-run
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x
```

For one photograph, use `--image data/my_room.jpg` instead of the video
argument. Leave the original media and bundle intact. Inspect `run_report.json`
for the floor alignment and scale assumptions. A single view leaves substantial
uncertainty about depth and hidden geometry.

## Validate and reconstruct

The local scaffold expects `data/my_room/pi3x`. For [calibrated frames](CONFIG.md#calibrated-frames),
replace the entire `input` object first.

```bash
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
```

`check-config` checks schema, paths and executable permissions. A dry run
prints the resolved settings without extracting frames. Neither verifies
GPU availability, starts Kit, authenticates Codex or evaluates scene quality.

**A live run sends selected room images, measurements and comparison sheets to
the configured model.** Codex may include the absolute paths of photo copies
and comparison sheets in model requests. Choose an output path whose parent
directories and folder names reveal no sensitive details. Check data permissions,
GPU costs and model usage before launching. The default run includes geometry
and appearance.

```bash
aha3d run --config runs/my_room/run.json
```

Follow [the selected scene and its evidence](PIPELINE.md#read-the-result).
Choose a fresh `--out` for any retry.

## Render on Modal

Use the same host CLI, without local Isaac Sim, `ISAAC_PYTHON` or an RTX GPU.
Modal runs Isaac Sim 6.2 on one L40S (sandbox GPU index `0`). It renders only:
Pi3X prep, frame extraction, Codex decisions, comparisons and revision
selection run on the host. For reconstruction, bring a prepared bundle and its
original media, or calibrated frames and cameras; `--modal` does not run Pi3X.

### Preview offline

From the checkout root, activate the [host environment](#install-the-host-cli).
For the real-input example, copy `configs/run.example.json` to
`runs/my_room/run.json`. Set `name`, `input` (see [input formats](CONFIG.md#input-formats)),
model IDs and `out` (for example `runs/my_room_modal`). Use a fresh output
path outside your inputs. The run file's `runtime` field is ignored with
`--modal`; omit `--runtime` and `--gpus` when using this backend.

```bash
aha3d modal-smoke --out runs/modal_smoke --minutes 10 --dry-run
aha3d check-config --modal --config runs/my_room/run.json
aha3d run --modal --config runs/my_room/run.json \
  --stage geometry --object-coverage main --rounds 0 --minutes 10 --dry-run
```

`check-config --modal` checks the scene file and local inputs without checking
local Kit or a GPU. Both execution commands default to preview without `--live`;
`--dry-run` makes that explicit and cannot be combined with `--live`.
These commands need no Modal SDK or authentication, and make no cloud or
model calls. Preview prints a plan without creating outputs; it does not
check whether inputs exist or verify cloud capacity, Kit startup or model access.

### Run only with owner approval

Get the owner's approval for **each** paid run, including smoke and retries.
Install the optional Modal SDK in the **host** environment and authenticate
locally to the approved account. Review and accept the [NVIDIA Isaac Sim license
terms](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) before
setting `ACCEPT_EULA=Y`. For reconstruction only, authenticate the host Codex
CLI too (`codex login status`, then `codex login` if needed).

```bash
python -m pip install -e '.[modal]'
modal setup
```

**Synthetic smoke:** This tests RTX rendering, calibrated markers and USD
editing without room data or model calls. Expect Modal charges only, which
can include image preparation, GPU, CPU and memory. Use a new directory that
does not yet exist.

```bash
ACCEPT_EULA=Y aha3d modal-smoke --out runs/modal_smoke --minutes 10 --live
```

The JSON result reports marker errors and paths to the downloaded `scene.usda`,
`scene_edited.usda`, `view_7.png` and `view_2.png`.

**Prepared reconstruction:** The following live version of the preview renders
one geometry proposal and reviews it. The CLI verifies Modal authentication
before the first model call, with a separate five-second host timeout. It starts
the App and Sandbox only at the first render. A live reconstruction can incur
both Modal and model charges. Check that input and data sharing are approved.

```bash
ACCEPT_EULA=Y aha3d run --modal --config runs/my_room/run.json \
  --stage geometry --object-coverage main --rounds 0 --minutes 10 --live
```

Open the selected `scene` in `<out>/isaac/result.json` and inspect its `evidence`.
Per-revision directories contain downloaded USD and RGB PNGs plus comparisons
built on the host. See [how to read the result](PIPELINE.md#read-the-result).

**Privacy:** Modal receives only the allowlisted Isaac worker source and the
synthetic request or validated scene and camera records. No room photos, raw
media, Pi3X bundle, host paths, model transcripts or credentials are uploaded
to the sandbox. Scene and camera records can still reveal details of the room.
Separately, the configured model receives selected photos, calibration, optional
measurements and render comparisons; model requests may include absolute image
paths. Use non-sensitive path names and keep real captures, logs, model
transcripts and run outputs private. Keep credentials out of the checkout,
uploads and chat.

**Time and failure:** `--minutes` takes a whole number from 1 to 10 (default 10).
It caps the lifetime of **one sandbox for the entire invocation**, not per
revision. The sandbox starts at the first render and reuses one Kit process;
Kit cold start, transfers and idle time waiting for the host's model calls all
use that same lifetime. Image preparation and model work can add wall time and
charges outside it; this is **not a dollar cap**. Leave room for cold starts.
Once the sandbox is allocated, SDK render waits use the remaining budget.
Live Modal needs a Unix main thread with no pre-existing `SIGALRM` handler or
active timer. Diagnostic and cleanup waits have separate short limits. The host
checks the sandbox deadline before dispatching each appearance proposal request,
including retries and corrections. Expiry does not interrupt a model turn
already dispatched or block review and selection of finished renders. On failure
or timeout there is no automatic replacement or local fallback. Keep partial
outputs, inspect `kit.log` if available, and check the Modal dashboard if
interrupted or cleanup is uncertain.
Any approved retry needs a fresh output directory.

### Modal verification

Each check used Isaac Sim 6.2 on one NVIDIA L40S. Both sandboxes shut down
after the runs.

**Synthetic smoke test** ([`9d0026d`](https://github.com/jasperjonkhans/aha-3d_isaac-migration/commit/9d0026de1d4a407533d8ac056d233efe941dd8b2)).
Both RGB images decoded at their requested sizes (320 × 224 and 192 × 144).
The largest of four marker reprojection errors was at most 0.185 px. Reopening
both USD stages confirmed the edited object's transform. The test took 456
seconds end to end under a 600-second sandbox limit. Wall time alone does
not measure billable usage.

**Real-room reconstruction** ([`8e6dd4c`](https://github.com/jasperjonkhans/aha-3d_isaac-migration/commit/8e6dd4c32a5b7652609c9661b16b9a8e3a3ab2a7)).
The controller used a Pi3X bundle prepared locally. The Modal renderer
returned five calibrated views per revision. The run finished with
`status=ok`, and the same worker rendered a sixth view of the selected
scene. A custom adapter routed geometry and appearance decisions to an
active Codex session. The standard `codex app-server` workflow remains
unverified end to end.

### Standalone Git-only smoke (#8)

Prefer `aha3d modal-smoke` for downloaded artifacts. The separate
`tools/isaac/modal_smoke.py` tool is not an extra step or a fallback to run
alongside it. Its offline manifest needs no Modal SDK:

```bash
python tools/isaac/modal_smoke.py
```

The launcher packages only the six listed files from Git `HEAD`, including
`src/aha3d/isaac/smoke.py`, not worktree changes. If the owner selects this tool
instead for a paid run, use the same host SDK (`modal==1.7.0`) and authentication,
review the manifest and accept the license before adding
`--launch-once --eula-already-accepted`. It uses one L40S sandbox with a
540-second limit and reports marker errors, not downloaded PNGs or USDs. Its
checkout-local `.runtime/isaac-modal-smoke.jsonl` receipt blocks another
submission; it never retries automatically. If interrupted, check the Modal
dashboard.

## CPU tests

Use the host environment from the repository root.

```bash
python -m pip install pytest usd-core
python -m pytest -q tests
```

The CLI integration test exercises both input formats with scripted model
responses and synthetic RGB. The tests use real OpenUSD authoring, camera
projection and reopening.

In a one-off offline check outside the standard test suite, we used
Isaac Sim 6.2 `SimulationApp` in headless mode to create, save, edit and reopen
live Kit USD stages. We replayed multiple CLI revisions with synthetic inputs
in a reduced CPU configuration that replaced Replicator/RTX capture with a
test double. Live reconstruction still requires an RTX GPU.

## Synthetic Kit smoke

On a licensed Isaac Sim 6.2 machine with a supported GPU at index 0, run this
from the checkout root with Isaac's Python. This test uses synthetic markers
and makes no model calls.

```bash
PYTHONPATH="$PWD/src" "$ISAAC_PYTHON" tests/isaac_kit_smoke.py "$(mktemp -d)"
```

Look for `Kit smoke passed` and the output path. The smoke checks two
off-center views with unequal focal lengths, projected marker positions,
saved filmback and edit/export/reopen. This validates the renderer separately
from any live reconstruction. For the hosted equivalent, see [Modal](#render-on-modal).
