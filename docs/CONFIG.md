# Configuration and CLI

Run `aha3d --help` or `aha3d run --help` for the installed command syntax.
Both configuration files use JSON with integer `schema_version` set to `1`.
Unknown keys are rejected. Start from the templates in `configs/` when
migrating an older configuration.

## Paths and profiles

Place `--root DIR` **before** the subcommand. Otherwise `AHA3D_ROOT`, then
`INDOOR_PROJECT_ROOT`, can select the project root. With neither set, an
editable install uses the checkout root and a wheel uses the working directory.

- Relative paths in JSON resolve from the project root. Path fields support
  `~`, `$VAR` and `${VAR}`. An unset variable in a required path is an error.
- The runtime path, `init --out`, `--scaffold-run`, `--upstream` and
  `--checkpoint` use the project root. Bare executable names use `PATH`.
- Relative `--config` paths, `run --out`, `prep --out`, `--image`, `--video`
  and `--frame-indices` use the current working directory.
- A frame's relative image path resolves beside its manifest.

`aha3d init --scaffold-run runs/my_room/run.json` creates the local profile
and a starter scene file. Use `--non-interactive` with supplied flags or
environment variables for unattended setup. `--force` replaces existing
configuration files. Keep runtime profiles private.

### Runtime profile

For local rendering, `configs/runtime.local.json` is the default. With no explicit profile,
`configs/runtime.json` is used if only that file exists. `--runtime` overrides
the run file's `runtime` setting. A profile name such as `lab` searches
`configs/lab.local.json`, `configs/lab.json` and `configs/runtime.lab.json` in order.

```json
{
  "schema_version": 1,
  "isaac_python": "${ISAAC_PYTHON}",
  "gpu": 0
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `isaac_python` | `${ISAAC_PYTHON}` | Isaac Sim 6.2 `python.sh` or Isaac environment Python. Set with `init --isaac-python`. |
| `gpu` | `0` | One nonnegative NVIDIA index. `init --gpu` overrides automatic selection. |
| `python` | Host CLI interpreter | Prep interpreter if `pi3x.python` is unset. Set with `init --python`. |
| `pi3x` | Omitted | Optional prep settings. `init` accepts `--pi3x-python`, `--pi3x-repo` and `--pi3x-checkpoint`. |

See [Pi3X setup](SETUP.md#optional-pi3x-preparation) for the full prep profile.

### Scene file

`name`, `out` and `input` are required alongside `schema_version`. This minimal
`runs/my_room/run.json` uses the default profile and reconstruction settings.

```json
{
  "schema_version": 1,
  "name": "my_room",
  "out": "runs/my_room",
  "input": {"pi3x": "data/my_room/pi3x"}
}
```

Keep outputs separate from all inputs. A directory can contain the scaffold's
`run.json`, but the run creates fresh working directories under `out`.
Choose a new `--out` on later attempts. Never symlink `source_frames` into a
prepared bundle or an image directory.

## Input formats

Choose exactly one source. The examples below show the value of `input`.

### Prepared Pi3X bundle

```json
{"pi3x": "data/my_room/pi3x"}
```

The bundle supplies `inputs.json` and `cameras.json`. Keep the original video
or photo available at the path recorded by prep. The CLI extracts the chosen
native frames into `<out>/source_frames/`. An optional `video` path must match
the recorded source. Omit `frames` and `cameras` in bundle mode.

`check-config` checks source identity, frame indices, timestamps and original
dimensions in the bundle metadata. For processed camera matrices, the
`processed_size_wh` values in `inputs.json` and `cameras.json` must agree.

### Calibrated frames

```json
{
  "frames": "data/my_room/rgb/manifest.json",
  "cameras": "data/my_room/cameras.json"
}
```

Omit `pi3x` and `video` in this mode. `frames` can also point to a directory
containing `manifest.json`. Supply one or more ordered, equal-size images. For example, a 640 × 480 image named
`frame_000012.png` beside the manifest uses the following record.

```json
{
  "size_wh": [640, 480],
  "frames": [{"source_frame": 12, "path": "frame_000012.png"}]
}
```

The matching `cameras.json` uses a rigid 4 × 4 camera-to-world transform in
metres with OpenCV camera axes (right, down, forward) and a Z-up world.
Here the camera is 1.5 m high and points along world +Y.

```json
{
  "calibration_mode": "per_frame",
  "frames": [
    {
      "source_frame": 12,
      "intrinsics_source": [[540, 0, 319.5], [0, 544, 239.5], [0, 0, 1]],
      "c2w": [[1, 0, 0, 0], [0, 0, 1, -2], [0, -1, 0, 1.5], [0, 0, 0, 1]]
    }
  ]
}
```

`source_frame` IDs must be unique, increasing, nonnegative integers in the
same order in both files. A slot is the zero-based list position. Use positive
focal lengths, zero skew and integer-indexed pixel centers. `intrinsics_source`
is the matrix for the original raster. With Pi3X-style `intrinsics`, supply
`processed_size_wh` at the top level of the camera file. Each axis uses
`f' = f * scale` and `c' = (c + 0.5) * scale - 0.5` when resizing.

### Optional reference samples

A bundle's `reference_samples.npz` is used when present. An explicit
`input.reference` path can supply aligned samples for either input and takes
precedence. Supply numeric `vertices` (N × 3 world positions) with an integer
`frame_slot` array of length N. Each slot indexes `frame_indices`, the array of
unique, nonnegative source IDs. Samples must match at least one source frame.
Keep positions in the camera file's world system.
When both files declare a 4 × 4 `world_transform`, the transforms must agree.

## Reconstruction settings

Omit the `geometry` or `appearance` object to use its defaults. The selected
models receive photos and render evidence. Choose IDs your account supports.
Both stages accept `reasoning_effort` of `low`, `medium`, `high` (default)
or `xhigh`.

| Setting | Default | Effect |
| --- | --- | --- |
| `geometry.enabled` | `true` | Geometry always runs. Leave this field out or set it to `true`. |
| `geometry.model` | `gpt-6.2-astra` | Proposes geometry, reviews evidence and selects a revision. |
| `geometry.coverage_mode` | `agent` | A single controller. Only `agent` is supported. |
| `geometry.object_coverage` | `all` | Request all visible static items or choose `main` to prioritize structure and major furniture. |
| `geometry.max_refinement_rounds` | `1` | Maximum additional geometry proposals. A nonnegative integer. |
| `geometry.task_instructions` | Omitted | Optional nonempty text for the geometry agent. |
| `appearance.enabled` | `true` | Set to `false` to stop after geometry. |
| `appearance.mode` | `full` | Propose and review materials and lighting. Only `full` is supported. |
| `appearance.model` | `gpt-6.2-sol` | Reviews the new appearance against the selected geometry. |

### Command overrides

`aha3d run --config runs/my_room/run.json` accepts the following overrides
for a single invocation. Add `--dry-run` to inspect the effective settings.

| Option | Effect |
| --- | --- |
| `--stage geometry` or `--stage all` | Disable or enable the appearance pass, respectively. |
| `--object-coverage main` or `--object-coverage all` | Change geometry scope. |
| `--rounds N` | Set the upper limit on geometry refinements. Zero still runs an initial proposal, render and review. |
| `--model ID` | Override both model IDs. Use JSON for separate IDs. |
| `--gpus N` | Use one local GPU index. CPU rendering and device lists are unsupported. |
| `--runtime PATH` | Change the local profile. |
| `--out DIR` | Change the run directory. |
| `--coverage-mode agent` and `--appearance-mode full` | Explicitly select the supported modes. |
| `--modal` | Render on Modal instead of local Kit. Ignores the run file's `runtime` field; cannot be combined with `--runtime` or `--gpus`. |
| `--live` | Enable paid Modal execution; mutually exclusive with `--dry-run`. Without `--live`, Modal only previews. |
| `--minutes N` | Total Modal sandbox lifetime, 1–10 minutes (default 10), shared by all revisions. |

No appearance-only, separate shell, parallel worker or browser export stage
is available in the Isaac CLI. The refinement limit bounds rendered revisions.
Model retries and corrections can add requests.

For reconstruction, `--live` and `--minutes` require `--modal`; local runs
still execute when `--dry-run` is omitted. Use `check-config --modal --config
<run.json>` to check inputs without a local runtime profile (`--runtime` is
not accepted in this mode). See [Modal setup and approval](SETUP.md#render-on-modal).

## Input preparation options

`aha3d prep` takes `--video FILE` or `--image FILE`, a new `--out DIR` and
an optional `--runtime`. Use `--upstream` and `--checkpoint` to supply the
Pi3 checkout and weights. Preview with `--dry-run`. Video sampling defaults to
`--num-frames 32` and also accepts `64`. Shorter videos use all frames.
An optional `--frame-indices FILE` supplies an increasing JSON list of the
same length, including both endpoints. `--pixel-limit` defaults to `255000`
(minimum `196`), and `--confidence` to `0.5` (strictly between zero and one).
