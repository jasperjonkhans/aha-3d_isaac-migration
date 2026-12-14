"""Check the published workcell against its calibrated inputs without starting Kit."""

import json
from pathlib import Path

import numpy as np
import pytest

from aha3d import cli


@pytest.mark.parametrize(('config', 'scene'), [
    ('run.json', 'scene.usda'),
    ('bench.json', 'bench.usda'),
])
def test_workcell_preview_matches_saved_cameras(tmp_path, capsys, config, scene):
    root = Path(__file__).resolve().parents[1]
    example = root / 'examples/workcell'
    assert cli.main(['--root', str(root), 'run', '--modal', '--dry-run',
                     '--config', str(example / config), '--out', str(tmp_path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['status'] == 'preview'
    inputs = cli._load_inputs(plan['input'], tmp_path)
    assert [Path(frame['path']).stem for frame in inputs.frames] == ['front', 'oblique']

    pytest.importorskip('pxr')
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(example / scene))
    assert not stage.GetCompositionErrors()
    if scene == 'bench.usda':
        original = Usd.Stage.Open(str(example / 'scene.usda'))
        expected = {p.GetName() for p in original.GetPrimAtPath('/World/Objects').GetChildren()
                    if not p.GetName().startswith(('Arm_', 'Gripper_'))}
        assert {p.GetName() for p in stage.GetPrimAtPath('/World/Objects').GetChildren()} == expected
        assert not stage.GetPrimAtPath('/World/Robot')

    width, height = inputs.size
    for slot in range(len(inputs.frames)):
        camera = UsdGeom.Camera.Get(stage, f'/World/Cameras/view_{slot}')
        assert camera
        frustum = camera.GetCamera().frustum
        world_to_clip = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
        # Back-project source pixels into world space, then project through the saved USD camera.
        for u, v in [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]:
            ray = np.linalg.solve(inputs.K(slot), [u, v, 1])
            world = Gf.Vec4d(*(inputs.pose(slot) @ [*ray, 1]))
            clip = world * world_to_clip
            assert clip[3] > 0
            x = (1 + clip[0] / clip[3]) * width / 2 - 0.5
            y = (1 - clip[1] / clip[3]) * height / 2 - 0.5
            assert (x, y) == pytest.approx((u, v), abs=1e-3)
