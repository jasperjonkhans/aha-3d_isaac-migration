# Agent-guided setup

Open the private checkout in a coding agent. Point it to the supplied
`.agents/skills/aha3d-reconstruct/SKILL.md` and describe your input. For
example, to stop before spending GPU time or sharing images, ask the agent
to do the following.

> Follow `.agents/skills/aha3d-reconstruct/SKILL.md`. I have the calibrated
> frames in `data/my_room/rgb` and cameras in `data/my_room/cameras.json`.
> Configure a geometry run for the main furniture with zero refinement rounds.
> Validate the configuration and show the dry run only.

## What to check in the plan

- **Machine.** The host runs `aha3d` and Codex. The configured Isaac Sim 6.2
  executable launches Kit on one NVIDIA GPU. Raw media needs a separate Pi3X
  environment. [Setup](SETUP.md) covers each prerequisite.
- **Input.** Use either a prepared Pi3X bundle with accessible source media or
  a frames manifest paired with cameras. For raw video or a single photo,
  `aha3d prep --dry-run` can preview preparation before a real bundle exists.
- **Scope.** The default includes one optional geometry refinement and a
  separate appearance proposal. Check the [run settings](CONFIG.md#reconstruction-settings)
  and choose a new output directory.
- **Privacy and cost.** Live decisions send selected source photos, calibration,
  optional measurements and render comparisons to the configured model.
  Choose a non-sensitive output path because model requests may include
  absolute image paths. Keep credentials, inputs, logs and outputs private.

When requesting a live run, specify the authorized stages and any cost
limits. Ask for the selected USD path, evidence and any validation gaps.
See [how to read the result](PIPELINE.md#read-the-result).
