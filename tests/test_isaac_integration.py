"""CLI to reopened USD via the real controller, runner subprocess and worker."""

import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aha3d.cli import main
from aha3d.io import file_record, inventory, read, write
from aha3d.isaac import controller

pytest.importorskip('pxr')
from pxr import Gf, Usd, UsdGeom, UsdLux


def _project(root, prepared):
    data = root / 'data'
    data.mkdir()
    photo = data / 'photo.png'
    image = Image.new('RGB', (1280, 720))
    # Pixel center (695.5, 359.5) on the source becomes (521.5, 269.5) at 960 x 540.
    image.paste((51, 112, 204), (680, 348, 712, 372))
    image.save(photo)
    pose = [[1, 0, 0, 1], [0, 0, 1, -2], [0, -1, 0, 1.5], [0, 0, 0, 1]]
    if prepared:
        # Pi3X processed dimensions are multiples of 14. The two resize factors differ.
        bundle = data / 'pi3x'
        write(bundle / 'inputs.json', {
            'schema_version': 1, 'source': str(photo), 'source_file': file_record(photo), 'source_kind': 'image',
            'source_fps': None, 'source_frame_count': 1, 'frame_indices': [0], 'timestamps_seconds': [0],
            'original_size_wh': image.size, 'processed_size_wh': [560, 322],
        })
        write(bundle / 'cameras.json', {
            'schema_version': 1, 'calibration_mode': 'per_frame', 'processed_size_wh': [560, 322],
            'world_transform': np.eye(4).tolist(), 'frames': [{
                'source_frame': 0, 'c2w': pose, 'intrinsics': [[420, 0, 251.5], [0, 322, 120.25], [0, 0, 1]],
            }],
        })
        np.savez(bundle / 'reference_samples.npz', vertices=[[1.25, 0, 1.25]], frame_slot=[0],
                 frame_indices=[0], world_transform=np.eye(4))
        paths = {'pi3x': 'data/pi3x'}
    else:
        write(data / 'manifest.json', {'size_wh': image.size, 'frames': [{'source_frame': 17, 'path': photo.name}]})
        write(data / 'cameras.json', {'calibration_mode': 'per_frame', 'frames': [{
            'source_frame': 17, 'c2w': pose, 'intrinsics_source': [[960, 0, 575.5], [0, 720, 269.5], [0, 0, 1]],
        }]})
        paths = {'frames': 'data', 'cameras': 'data/cameras.json'}

    worker = Path(__file__).with_name('isaac_cpu_worker.py')
    launcher = root / 'cpu worker.sh'
    launcher.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, str(worker)])} "$@"\n')
    launcher.chmod(0o700)
    write(root / 'configs/runtime.local.json', {'schema_version': 1, 'isaac_python': str(launcher), 'gpu': 0})
    write(root / 'run.json', {'schema_version': 1, 'name': 'room', 'out': 'run', 'input': paths})
    return ['--root', str(root), 'run', '--config', str(root / 'run.json'), '--rounds', '0']


def _scripted_turns(monkeypatch, selection):
    answers = {
        'geometry_proposal': {
            'objects': [{'id': 'marker', 'shape': 'box', 'center': [1.25, 0, 1.25], 'size': [0.1] * 3}],
            'lights': [{'id': 'fill', 'type': 'dome', 'intensity': 500}],
        },
        'geometry_review_r001': {'selected_revision': 'r001', 'reason': 'Aligned', 'next_scene': None},
        'appearance_proposal': {
            'materials': [{'id': 'marker', 'color': [0.2, 0.5, 0.8], 'roughness': 0.4, 'metallic': 0}],
            'lights': [{'id': 'fill', 'type': 'dome', 'intensity': 700}],
        },
        'appearance_review': {'selected_revision': selection, 'reason': 'Better color match'},
    }
    calls = {}

    def turn(thread, directory, record, text, attached, *, before_dispatch=None):
        assert before_dispatch is None
        record['attempts'].append({})
        name = record['name']
        calls[name] = attached
        return json.dumps({'decision_kind': name, 'payload_json': json.dumps(answers[name])})

    monkeypatch.setattr(controller._DecisionThread, '_turn', turn)
    return calls


@pytest.mark.parametrize('prepared', [True, False], ids=['pi3x', 'calibrated'])
def test_cli_selects_calibrated_editable_usd(tmp_path, monkeypatch, capsys, prepared):
    args = _project(tmp_path, prepared)
    inputs = inventory(tmp_path / 'data')
    calls = _scripted_turns(monkeypatch, 'r002')
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    output = tmp_path / 'run/isaac'
    assert result == read(output / 'result.json')
    assert result['geometry_revision'] == 'r001' and result['revision'] == 'r002'
    first, selected = [revision['views'][0] for revision in result['revisions']]
    assert result['evidence'] == [selected]
    assert calls['geometry_proposal'] == [first['photo']]
    assert calls['geometry_review_r001'] == calls['appearance_proposal'] == [first['comparison']]
    assert calls['appearance_review'] == [first['comparison'], selected['comparison']]
    assert selected['rgb_mae'] < first['rgb_mae']
    assert selected['source_frame'] == (0 if prepared else 17)
    with Image.open(selected['comparison']) as sheet:
        assert sheet.size == (2880, 564)
        assert [sheet.getpixel((521 + 960 * i, 269 + 24)) for i in range(3)] == [
            (51, 112, 204), (51, 128, 204), (0, 32, 0)]
    with Image.open(selected['render']) as render:
        y, x = np.where(np.asarray(render)[:, :, 2] > 100)
        assert (x.mean(), y.mean()) == pytest.approx((521.5, 269.5), abs=0.1)

    observations = read(result['observations'])
    np.testing.assert_allclose(observations['cameras'][0]['K'], [[720, 0, 431.5], [0, 540, 202], [0, 0, 1]])
    if prepared:
        assert observations['pi3x'][0]['cells'][0]['median_world_xyz_m'] == [1.25, 0, 1.25]
        assert (tmp_path / 'run/source_frames/frame_000000.png').is_file()
    else:
        assert observations['pi3x'] is None
        assert not (tmp_path / 'run/source_frames').exists()

    assert Path(result['scene']) == output / 'r002/scene.usda'
    stage = Usd.Stage.Open(result['scene'])
    intensity = UsdLux.DomeLight.Get(stage, '/World/Lights/fill').GetIntensityAttr()
    assert intensity.Get() == 700
    frustum = UsdGeom.Camera.Get(stage, '/World/Cameras/view_0').GetCamera().frustum
    clip = Gf.Vec4d(1.25, 0, 1.25, 1) * frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    pixel = (1 + clip[0] / clip[3]) * 480 - 0.5, (1 - clip[1] / clip[3]) * 270 - 0.5
    assert pixel == pytest.approx((521.5, 269.5), abs=1e-4)
    assert intensity.Set(750)
    edited = str(tmp_path / 'edited.usda')
    assert stage.GetRootLayer().Export(edited)
    copy = Usd.Stage.Open(edited)
    assert UsdLux.DomeLight.Get(copy, '/World/Lights/fill').GetIntensityAttr().Get() == 750
    assert main(args) == 1
    assert read(output / 'result.json') == result
    assert inventory(tmp_path / 'data') == inputs


def test_cli_never_publishes_an_unreviewed_scene(tmp_path, monkeypatch, capsys):
    args = _project(tmp_path, prepared=True)
    inputs = inventory(tmp_path / 'data')
    _scripted_turns(monkeypatch, 'r999')
    assert main(args) == 1
    output = tmp_path / 'run/isaac'
    assert 'appearance_review' in capsys.readouterr().err
    assert (output / 'r002/evidence.json').is_file()
    assert not (output / 'result.json').exists()
    assert inventory(tmp_path / 'data') == inputs
