# Setup and verification

Run the following commands from the checkout root in Bash on Linux. Keep
the host CLI, Isaac Sim and any Pi3X environment separate.

| Environment | What to install | Used for |
| --- | --- | --- |
| Host | Python 3.11+ and this package | CLI, image decoding, model decisions, comparisons |
| Isaac Sim | NVIDIA Isaac Sim 6.2 with Kit, RTX, Replicator and its own OpenUSD bindings | Authoring and rendering a scene revision |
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

Follow NVIDIA's [Isaac Sim 6.2 workstation instructions](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html)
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

The scaffold expects `data/my_room/pi3x`. For [calibrated frames](CONFIG.md#calibrated-frames),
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
from any live reconstruction.

For the private migration's Modal check, confirm the license and budget before
launch. Limit it to one synthetic test and ten GPU minutes. Keep real room
data and credentials out of uploads.

Preview the optional launcher's manifest from the checkout root. This offline
dry run needs no Modal SDK and performs no RTX rendering.

```bash
python tools/isaac/modal_smoke.py
```

For the paid RTX test, review the six source files listed from Git `HEAD`,
install `modal==1.7.0` on the host and authenticate locally. After accepting
NVIDIA's license and approving the cost, add `--launch-once --eula-already-accepted`
to the command. The launcher sends only those committed files to one L40S
sandbox with a 540-second lifetime limit. It never retries automatically.
The checkout-local receipt at `.runtime/isaac-modal-smoke.jsonl` blocks a
second submission. If interrupted, check the Modal dashboard for the run status.
