# AHA-3D Contributor & Agent Contract

This document defines the engineering standards and operating guidelines for contributors and coding agents working in this repository.

## Engineering Principles

- **Use the simplest implementation.** Choose the minimum clean change that fulfills the request.
- **No backward-compatibility shims.** Do not add legacy wrappers, fallback aliases, or dead code paths unless explicitly requested.
- **No unnecessary checks or gates.** Avoid redundant validation, content hashing, or workflow prerequisites. If a new gate is genuinely needed, explain why before adding it.
- **Explain unrequested changes.** Explicitly call out any behavior or detail changed beyond the user's request.
- **Preserve inputs.** Keep original media, calibrated frames, Pi3X bundles and saved scenes intact. Use a fresh output directory for each run.

## Guiding Users Through Reconstruction Setup

When a user asks to configure AHA-3D on their machine or launch a reconstruction run, follow [.agents/skills/aha3d-reconstruct/SKILL.md](.agents/skills/aha3d-reconstruct/SKILL.md) through setup and execution.

1. For local rendering, check `configs/runtime.local.json` for the Isaac Sim 6.2 Python executable and NVIDIA GPU index. Generate a missing local profile with `aha3d init`. Configure Pi3X only for raw input preparation.
2. Scaffold or update a per-scene `run.json` based on `configs/run.example.json`. Use a prepared Pi3X bundle or calibrated frames with cameras.
3. Validate with `aha3d check-config --config <run.json>` and preview with `aha3d run --config <run.json> --dry-run` before running expensive stages. For [Modal](docs/SETUP.md#render-on-modal), skip the local renderer profile, add `--modal` to both commands, and obtain owner approval before any paid run.

## Development

- Keep real captures and their reconstructions, credentials, checkpoints, logs, model transcripts and run directories out of source control. The same privacy rules apply to issues and pull requests.
- Public examples may include original synthetic images, calibration and selected reconstruction assets, such as a robot workcell. Document their provenance and remove local paths and metadata that could identify a user or machine.
- Keep all machine-local paths in `configs/runtime.local.json` (git-ignored) or environment variables (`${ENV_VAR}`).
- Write all new documentation, code, and filenames in English.
- Run `python -m pytest -q tests` with `pytest` and `usd-core` installed in the host test environment. Keep `usd-core` out of Isaac's Python. See [verification](docs/SETUP.md#cpu-tests) for separate CPU and Kit checks.
- Build the documentation locally with `python -m pip install -e ".[docs]"` and `mkdocs build --strict`.
- Respect third-party license boundaries documented in [LICENSE](LICENSE), [DISTRIBUTION.md](DISTRIBUTION.md), and [THIRD_PARTY.md](THIRD_PARTY.md).
