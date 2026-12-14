# AHA-3D for Isaac Sim 6.2

Turn calibrated images into an editable OpenUSD scene. AHA-3D uses Isaac
Sim to author geometry, cameras, materials and lights, then compares calibrated
RTX renders against the source photographs. Each revision has its own USD file
and evidence. A review selects the scene to keep.

## Choose a starting point

| I have… | Next step |
| --- | --- |
| No input yet | [Explore the two-view robot workcell and edit its USD](https://github.com/jasperjonkhans/aha-3d_isaac-migration/tree/main/examples/workcell) |
| A video or one photograph | [Install the host and prepare a Pi3X bundle](SETUP.md) |
| A prepared bundle and its original media | [Check the bundle and source](CONFIG.md#prepared-pi3x-bundle) |
| Calibrated RGB frames | [Supply a manifest and camera file](CONFIG.md#calibrated-frames) |
| An existing run | [Find the selected scene and inspect evidence](PIPELINE.md#read-the-result) |
| A coding agent | [Generate and validate the run files](AGENT_GUIDE.md) |
| A development checkout | [Run the CPU tests](SETUP.md#cpu-tests) and inspect the [USD contract](ISAAC_SCENE.md) |

## Preview before spending GPU time

For local rendering, [configure the machine and run file](SETUP.md#configure-the-machine),
then check the inputs and preview the geometry plan. Without local Isaac Sim
or an RTX GPU, use the [Modal setup and offline preview](SETUP.md#render-on-modal).

```bash
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --stage geometry --object-coverage main --rounds 0 --dry-run
```

A live run sends selected room images and measurements to the configured model.
Keep sensitive inputs, local configuration, model transcripts and run outputs
private. See [settings and costs](CONFIG.md#reconstruction-settings) before
starting a reconstruction.
