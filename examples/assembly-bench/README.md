# Assembly bench comparisons

These screenshots show one station in the CESI LINEACT lab. The
reconstruction used 25 calibrated photographs from `WORKSTATION_PT` and
reference points triangulated across views. It covers the bench, wheel,
fixtures and parts. The adjacent tables and the rest of the lab were
outside the requested area.

## Photo and render

[View the three comparisons](comparison.jpg)

| Row | Frame | USD camera | View |
| --- | ---: | --- | --- |
| Top | 0864 | `view_18` | Bench from above |
| Middle | 0452 | `view_0` | Front of the bench |
| Bottom | 0855 | `view_12` | Wheel and parts bins |

Frame numbers start at zero in the dataset's `rgb.txt`. A local run used
a custom Codex adapter and Python helpers to fit the objects. Isaac Sim 6.2
Kit wrote the OpenUSD stage. Blender Cycles 4.3 rendered these CPU previews.
The standard [reconstruction pipeline](../../docs/PIPELINE.md) uses RTX.

The third column shows twice the absolute difference in each RGB channel,
clipped to the display range. Differences include lighting, reflections
and unmodeled objects. A bright pixel alone cannot tell you how far a
surface moved.

## Depth mesh and scene geometry

[View the depth comparisons](geometry.jpg)

We used the depth frames for this additional check after reconstruction.
The meshes and depth maps shown here are specific to this example. The
standard review loop compares RGB images.

The recorded depths have a systematic offset relative to points triangulated
from the photos. We estimated a single inverse-depth offset using 14,126
observations from 20 other input views. We excluded all five RGB review
views from this fit. For a positive raw depth value `d`, the estimated
camera depth in metres is `1 / (5000 / d - 0.05431733)`. The conversion
is empirical and specific to this capture.

For each view we projected every fourth depth pixel into 3D and joined
neighboring samples into triangles. We limited the mesh to the workbench
area and discarded triangles spanning 8 cm or more in depth. Both geometry
views use the same camera, lighting and matte material.

The last column shows the absolute difference in depth along the camera's
optical axis at pixels where both surfaces are visible. The floor is excluded.
The scale runs from purple at zero through green at 5 cm to yellow at
10 cm or more. Gray indicates no comparison.

| Frame | Pixels compared | Median absolute depth difference |
| ---: | ---: | ---: |
| 0864 | 541,816 | 3.5 cm |
| 0855 | 1,241,878 | 1.6 cm |

The values describe agreement in these views after alignment. They include
sensor noise, pose uncertainty and occlusions. Verify dimensions independently
before using the scene for a physical task.

## Optional robot

[View the bench with a robot](robot.jpg)

The arm was absent from the source bench. We mounted a separately imported
[Franka Panda with hand](https://github.com/Gepetto/example-robot-data/tree/8f5f4206ef32a3604d3c8f615e11e0c5554fc2dd/robots/panda_description)
in the completed scene and rendered it from the camera for frame 0855.
The pose is static. [Robot model](https://github.com/frankarobotics/franka_ros/tree/ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98/franka_description)
© 2023 Franka Robotics GmbH, Apache License 2.0.

## Image credits

Photos and depth data © 2026 CESI LINEACT. Sunil Choudhary, Mickyas Tamiru
Asfaw, Aristide Laignel, Nicolas Ragot, Vincent Havard, Kristian Arian Fenech
and Yohan Dupuis. [Physical and Digital Twin Industrial RGBD Dataset with same
camera trajectory for 3D vision applications, version 1](https://doi.org/10.5281/zenodo.20830059)
· [Paper](https://doi.org/10.1007/978-3-032-39518-4_8)

We resized selected views and arranged them alongside renders and computed
differences. The [Zenodo record](https://zenodo.org/records/20830059) lists
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[authors' project page](https://dataset-tools-dca5ac.gitlab.io/#bibtex)
specifies academic research use only. Check with the authors before other
uses. The project's software license does not cover the source imagery.
