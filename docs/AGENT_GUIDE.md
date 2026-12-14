# Agent-guided setup

Open your local checkout in a coding agent. Point it to the supplied
`.agents/skills/aha3d-reconstruct/SKILL.md` and describe your input. For
example, to stop before spending GPU time or sharing images, ask the agent
to do the following.

> Follow `.agents/skills/aha3d-reconstruct/SKILL.md`. I have the calibrated
> frames in `data/my_room/rgb` and cameras in `data/my_room/cameras.json`.
> Configure a geometry run for the main furniture with zero refinement rounds.
> Validate the configuration and show the dry run only.

## What to check in the plan

- **Renderer.** The host runs `aha3d` and Codex. Render with local Isaac Sim
  6.2 on an RTX GPU, or use [Modal](SETUP.md#render-on-modal) without local Kit
  or a local runtime profile. Raw media still needs separate Pi3X preparation.
- **Input.** Use either a prepared Pi3X bundle with accessible source media or
  a frames manifest paired with cameras. For raw video or a single photo,
  `aha3d prep --dry-run` can preview preparation before a real bundle exists.
- **Scope.** The default includes one optional geometry refinement and a
  separate appearance proposal. Check the [run settings](CONFIG.md#reconstruction-settings)
  and choose a new output directory.
- **Privacy and cost.** Live decisions send selected source photos, calibration,
  optional measurements and render comparisons to the configured model.
  Choose a non-sensitive output path because model requests may include
  absolute image paths. Keep credentials, real captures, logs and run outputs
  private. For public issues, reproduce the problem with synthetic data and
  remove local paths from the error message.

For Modal, preview and report the plan first. Each paid run, even a synthetic
smoke or retry, needs explicit owner approval before adding `--live`. The
shared sandbox lifetime limit is not a spending limit. For any live run,
specify the authorized stages and costs. Ask for the selected USD path,
evidence and validation gaps. See [how to read the result](PIPELINE.md#read-the-result).
