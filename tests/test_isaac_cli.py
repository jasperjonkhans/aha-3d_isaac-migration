"""CPU-only coverage of the public Isaac CLI, including real input normalization."""
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from PIL import Image
import pytest

from aha3d.cli import main
from aha3d.io import file_record
from aha3d.video_input.fixed_inputs import Inputs


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    executable = tmp_path / 'isaac' / 'python.sh'
    executable.parent.mkdir()
    executable.touch(mode=0o755)
    alias = executable.with_name('isaac-python.sh')
    alias.symlink_to(executable)
    monkeypatch.setenv('ISAAC_PYTHON', str(alias))
    runtime = write_json(tmp_path / 'configs/runtime.local.json', {
        'schema_version': 1, 'isaac_python': '${ISAAC_PYTHON}', 'gpu': 2,
    })
    (tmp_path / 'rgb').mkdir()
    expected_k = [[17, 0, 7], [0, 22, 3], [0, 0, 1]]
    frames, cameras = [], []
    for slot, identity in enumerate((3, 10)):
        name = f'{identity}.png'
        Image.new('RGB', (12, 8), (slot * 80, 50, 25)).save(tmp_path / 'rgb' / name)
        frames.append({'source_frame': identity, 'timeline_frame': identity + 1, 'slot': slot, 'path': name})
        pose = np.eye(4)
        pose[0, 3] = slot + 0.25
        cameras.append({'source_frame': identity, 'c2w': pose.tolist(), 'intrinsics_source': expected_k})
    write_json(tmp_path / 'rgb/manifest.json', {'size_wh': [12, 8], 'frames': frames})
    write_json(tmp_path / 'cameras.json', {'calibration_mode': 'per_frame', 'frames': cameras})
    data = {'schema_version': 1, 'name': 'synthetic', 'out': 'runs/scene',
            'input': {'frames': 'rgb', 'cameras': 'cameras.json'}}
    run = write_json(tmp_path / 'run.json', data)
    return tmp_path, runtime, run, data


@pytest.fixture
def controller(monkeypatch):
    calls = []
    stub = ModuleType('aha3d.isaac.controller')
    stub.result = {'status': 'ok', 'revision': 'r001', 'evidence': {}}

    def reconstruct(inputs, out, *, isaac_python, gpu, geometry, appearance, reference=None):
        calls.append((inputs, out, isaac_python, gpu, geometry, appearance, reference))
        return {'scene': str(out / 'r001/scene.usda'), **stub.result}

    stub.reconstruct = reconstruct
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return calls, stub


def cli(root, *args):
    return main(['--root', str(root), *map(str, args)])


def test_run_hands_real_positional_calibration_to_isaac(project, controller, capsys):
    root, runtime, run, data = project
    calls, _ = controller
    data['geometry'] = {'model': 'geometry-test', 'reasoning_effort': 'low', 'task_instructions': 'Keep the desk.'}
    data['appearance'] = {'model': 'appearance-test', 'reasoning_effort': 'medium'}
    write_json(run, data)
    raw_manifest = (root / 'rgb/manifest.json').read_bytes()
    assert cli(root, 'run', '--config', run) == 0
    inputs, out, executable, gpu, geometry, appearance, reference = calls.pop()
    assert isinstance(inputs, Inputs)
    assert inputs.size == (12, 8)
    assert [frame['source_frame'] for frame in inputs.frames] == [3, 10]
    assert [frame['timeline_frame'] for frame in inputs.frames] == [4, 11]
    assert [frame['slot'] for frame in inputs.frames] == [0, 1]
    assert inputs.frames[1]['path'] == str(root / 'rgb/10.png')
    assert inputs.pose(1)[0, 3] == 1.25
    np.testing.assert_array_equal(inputs.K(1), [[17, 0, 7], [0, 22, 3], [0, 0, 1]])
    assert out == root / 'runs/scene'
    assert executable == str(root / 'isaac/isaac-python.sh') and gpu == 2
    assert reference is None
    assert geometry == {'model': 'geometry-test', 'reasoning_effort': 'low', 'task_instructions': 'Keep the desk.',
                        'coverage_mode': 'agent', 'object_coverage': 'all', 'max_refinement_rounds': 1}
    assert appearance == {'enabled': True, 'mode': 'full', 'model': 'appearance-test', 'reasoning_effort': 'medium'}
    assert json.loads(capsys.readouterr().out)['scene'] == str(out / 'r001/scene.usda')
    assert (root / 'rgb/manifest.json').read_bytes() == raw_manifest
    assert not calls


def test_dry_run_and_run_resolve_same_overrides(project, controller, capsys):
    root, runtime, run, data = project
    calls, stub = controller
    args = ('run', '--config', run, '--runtime', runtime, '--out', root / 'custom', '--stage', 'geometry',
            '--model', 'test-model', '--rounds', '0', '--gpus', '7', '--object-coverage', 'main',
            '--coverage-mode', 'agent', '--appearance-mode', 'full')
    assert cli(root, *args, '--dry-run') == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['backend'] == 'isaac'
    assert not calls and not (root / 'custom').exists()
    assert cli(root, *args) == 0
    _, out, executable, gpu, geometry, appearance, _ = calls.pop()
    assert (str(out), executable, gpu) == (plan['out'], plan['isaac_python'], plan['gpu'])
    assert geometry == plan['geometry'] and appearance == plan['appearance']
    assert gpu == 7 and out == root / 'custom'
    assert geometry['model'] == appearance['model'] == 'test-model'
    assert geometry['max_refinement_rounds'] == 0 and geometry['object_coverage'] == 'main'
    assert appearance['enabled'] is False
    capsys.readouterr()
    stub.result['status'] = 'failed'
    assert cli(root, *args) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'failed'


@pytest.mark.parametrize('bundled_reference', [False, True])
def test_run_extracts_a_prepared_pi3x_image_without_pi3x_runtime(project, controller, capsys, bundled_reference):
    root, _, run, data = project
    calls, _ = controller
    source = root / 'rgb/3.png'
    bundle = root / 'bundle'
    meta = {
        'source': str(source), 'source_file': file_record(source), 'frame_indices': [0], 'timestamps_seconds': [0],
        'source_kind': 'image', 'source_fps': 1, 'source_frame_count': 1, 'original_size_wh': [12, 8],
    }
    write_json(bundle / 'inputs.json', meta)
    write_json(bundle / 'cameras.json', {'calibration_mode': 'per_frame', 'frames': [
        {'source_frame': 0, 'intrinsics_source': [[18, 0, 5], [0, 15, 3], [0, 0, 1]], 'c2w': np.eye(4).tolist()},
    ]})
    reference = bundle / 'reference_samples.npz' if bundled_reference else None
    if reference:
        np.savez(reference, points=np.zeros((1, 3)))
    data['input'] = {'pi3x': 'bundle'}
    write_json(run, data)
    assert cli(root, 'check-config', '--config', run) == 0
    assert 'Status: OK' in capsys.readouterr().out
    out = root / data['out']
    assert not calls and not out.exists()
    assert cli(root, 'run', '--config', run, '--dry-run') == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['input'].get('reference') == (str(reference) if reference else None)
    assert not calls and not out.exists()
    assert cli(root, 'run', '--config', run) == 0
    inputs, _, _, _, _, _, actual_reference = calls.pop()
    assert inputs.frames_path == out / 'source_frames/manifest.json'
    assert Path(inputs.frames[0]['path']) == out / 'source_frames/frame_000000.png'
    assert inputs.cameras_path == bundle / 'cameras.json'
    assert actual_reference == reference
    assert (bundle / 'inputs.json').read_text() == json.dumps(meta)
    assert file_record(source) == meta['source_file']
    assert cli(root, 'run', '--config', run, '--out', bundle / 'run') == 1
    assert 'outside the prepared Pi3X bundle' in capsys.readouterr().err
    assert not calls and not (bundle / 'run').exists()


def test_run_rejects_misaligned_camera_slots(project, controller, capsys):
    root, _, run, _ = project
    calls, _ = controller
    path = root / 'cameras.json'
    cameras = json.loads(path.read_text())
    cameras['frames'].reverse()
    write_json(path, cameras)
    assert cli(root, 'run', '--config', run) == 1
    assert 'identity/order' in capsys.readouterr().err
    assert not calls


def test_check_config_requires_executable_isaac_but_not_optional_prep_paths(project, controller, capsys):
    root, runtime, run, _ = project
    calls, _ = controller
    profile = json.loads(runtime.read_text())
    profile['pi3x'] = {'python': '${TEST_UNSET_PI3X_PYTHON}', 'repo': 'missing', 'checkpoint': 'absent'}
    write_json(runtime, profile)
    assert cli(root, 'check-config', '--config', run) == 0
    assert 'Isaac Python' in capsys.readouterr().out
    (root / 'isaac/python.sh').chmod(0o644)
    assert cli(root, 'check-config', '--config', run) == 1
    assert 'runtime.isaac_python: file is not executable' in capsys.readouterr().out
    assert not calls


@pytest.mark.parametrize(('section', 'value', 'error'), [
    ('geometry', {'coverage_mode': 'parallel'}, 'geometry.coverage_mode'),
    ('geometry', {'enabled': False}, 'geometry.enabled'),
    ('geometry', {'shell_stage': {'enabled': True}}, 'shell_stage'),
    ('geometry', {'max_refinement_rounds': None}, 'geometry.max_refinement_rounds'),
    ('appearance', {'mode': 'fast_analytical'}, 'appearance.mode'),
    ('export_browser', {'enabled': True}, 'export_browser'),
])
def test_check_and_run_reject_unsupported_settings(project, controller, capsys, section, value, error):
    root, _, run, data = project
    calls, _ = controller
    data[section] = value
    write_json(run, data)
    assert cli(root, 'check-config', '--config', run) == 1
    assert error in capsys.readouterr().out
    assert cli(root, 'run', '--config', run, '--dry-run') == 1
    assert error in capsys.readouterr().err
    assert not calls


@pytest.mark.parametrize('flags', [('--gpus', 'cpu'), ('--gpus', '0,1'), ('--stage', 'appearance'), ('--export-browser',)])
def test_run_rejects_legacy_flags(project, flags):
    root, _, run, _ = project
    with pytest.raises(SystemExit) as exc:
        cli(root, 'run', '--config', run, *flags)
    assert exc.value.code == 2


def test_init_scaffolds_native_profiles(project, monkeypatch):
    root, _, _, _ = project
    monkeypatch.setattr('aha3d.oss_config.shutil.which', lambda _: None)
    assert cli(root, 'init', '--non-interactive', '--out', 'configs/test.local.json', '--gpu', '1',
               '--scaffold-run', 'runs/room/run.json') == 0
    runtime = json.loads((root / 'configs/test.local.json').read_text())
    assert runtime['isaac_python'] == str(root / 'isaac/isaac-python.sh')
    assert set(runtime) == {'schema_version', 'isaac_python', 'gpu'}
    assert runtime['gpu'] == 1
    run = json.loads((root / 'runs/room/run.json').read_text())
    assert run['runtime'] == 'configs/test.local.json'
    assert run['input'] == {'pi3x': 'data/room/pi3x'}
    assert run['geometry']['coverage_mode'] == 'agent' and run['appearance']['enabled'] is True
    assert 'shell_stage' not in run['geometry'] and 'export_browser' not in run


def test_prep_dispatch_and_preview_do_not_require_isaac(project, capsys, monkeypatch):
    root, runtime, _, _ = project
    monkeypatch.delenv('ISAAC_PYTHON')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    script = root / 'tools/pi3x/reconstruct.py'
    script.parent.mkdir(parents=True)
    script.touch()
    args = ('prep', '--video', root / 'rgb/3.png', '--runtime', runtime,
            '--upstream', 'pi3x', '--checkpoint', 'weights.pt', '--out', root / 'bundle')
    assert cli(root, *args, '--dry-run') == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['gpu'] == 2
    assert plan['command'] == [
        os.path.abspath(sys.executable), str(script), '--image', str(root / 'rgb/3.png'),
        '--upstream', str(root / 'pi3x'),
        '--checkpoint', str(root / 'weights.pt'), '--output', str(root / 'bundle'), '--num-frames', '32',
        '--pixel-limit', '255000', '--confidence', '0.5',
    ]
    spawned = []

    def run_pi3x(cmd, *, cwd, env, check):
        spawned.append((cmd, cwd, env['CUDA_VISIBLE_DEVICES'], check))

    monkeypatch.setattr('aha3d.cli.subprocess.run', run_pi3x)
    assert cli(root, *args) == 0
    assert spawned == [(plan['command'], root, '2', True)]
    assert not (root / 'bundle').exists()
