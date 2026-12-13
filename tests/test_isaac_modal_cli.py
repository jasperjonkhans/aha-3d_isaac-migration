"""Exercise the Modal CLI without a Kit installation, cloud access, or model calls."""
import builtins
import json
import os
import sys
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from aha3d import cli
from aha3d.isaac import controller, modal_runner, smoke


def _main(root, *args):
    return cli.main(['--root', str(root), *map(str, args)])


def _unexpected(*args, **kwargs):
    pytest.fail('Unexpected local runtime, renderer, or input/model access')


def _disable_local_runtime(monkeypatch):
    monkeypatch.delenv('ISAAC_PYTHON', raising=False)
    monkeypatch.setattr(cli.cfg, 'load_runtime', _unexpected)
    monkeypatch.setattr(cli.cfg, 'resolve_runtime_path', _unexpected)
    monkeypatch.setattr(cli.rt_helpers, 'visible_gpus', _unexpected)
    monkeypatch.setattr(controller, '_evaluate', _unexpected)


@pytest.fixture
def project(tmp_path, monkeypatch):
    _disable_local_runtime(monkeypatch)
    Image.new('RGB', (16, 12), (20, 40, 100)).save(tmp_path / 'source.png')
    (tmp_path / 'frames.json').write_text(json.dumps({
        'size_wh': [16, 12], 'frames': [{'source_frame': 12, 'path': 'source.png'}],
    }))
    (tmp_path / 'cameras.json').write_text(json.dumps({'calibration_mode': 'per_frame', 'frames': [{
        'source_frame': 12, 'intrinsics_source': [[20, 0, 7.5], [0, 20, 5.5], [0, 0, 1]],
        'c2w': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }]}))
    run = tmp_path / 'run.json'
    run.write_text(json.dumps({
        'schema_version': 1, 'name': 'room', 'out': 'output', 'runtime': '${UNSET_LOCAL_PROFILE}',
        'input': {'frames': 'frames.json', 'cameras': 'cameras.json'},
    }))
    return tmp_path, run


@pytest.fixture
def offline_only(monkeypatch):
    original_import = builtins.__import__
    env_get = type(os.environ).__getitem__

    def no_cloud_import(name, *args, **kwargs):
        if name.split('.')[0] in {'modal', 'isaacsim', 'pxr'}:
            pytest.fail(f'Unexpected import in offline mode: {name}')
        return original_import(name, *args, **kwargs)

    def no_credentials(environ, key):
        if key == 'ACCEPT_EULA' or key.startswith(('MODAL_', 'OPENAI_', 'CODEX_')):
            pytest.fail(f'Unexpected environment read in offline mode: {key}')
        return env_get(environ, key)

    monkeypatch.setattr(builtins, '__import__', no_cloud_import)
    monkeypatch.setattr(type(os.environ), '__getitem__', no_credentials)
    monkeypatch.setattr(modal_runner, 'ModalRenderer', _unexpected)
    monkeypatch.setattr(cli, '_load_inputs', _unexpected)
    monkeypatch.setattr(controller, 'reconstruct', _unexpected)


@pytest.mark.parametrize('flags,minutes', [((), 10), (('--dry-run', '--minutes', '1'), 1)])
def test_modal_commands_preview_without_cloud_or_local_runtime(project, offline_only, monkeypatch, capsys, flags, minutes):
    root, run = project
    monkeypatch.chdir(root)
    for args, mode, folder in [(('run', '--config', run, '--modal', '--stage', 'geometry'), 'reconstruction', 'output'),
                               (('modal-smoke', '--out', 'smoke'), 'smoke', 'smoke')]:
        assert _main(root, *args, *flags) == 0
        plan = json.loads(capsys.readouterr().out)
        assert (plan['status'], plan['backend'], plan['mode']) == ('preview', 'modal', mode)
        assert (plan['gpu_type'], plan['gpu'], plan['image']) == ('L40S', 0, 'nvcr.io/nvidia/isaac-sim:6.2.0')
        assert (plan['minutes'], plan['sandbox_timeout_seconds']) == (minutes, minutes * 60)
        assert plan['out'] == str(root / folder) and not (root / folder).exists()
        assert 'isaac_python' not in plan
        if mode == 'smoke':
            assert 'scene_edited.usda' in plan['artifacts']
        else:
            assert plan['appearance']['enabled'] is False
            assert 'isaac/result.json' in plan['artifacts']


def test_check_config_modal_still_checks_inputs(project, offline_only, capsys):
    root, run = project
    args = ('check-config', '--config', run, '--modal')
    assert _main(root, *args) == 0
    validated = capsys.readouterr().out
    assert 'Status: OK' in validated and 'L40S' in validated and 'Isaac Python' not in validated
    (root / 'cameras.json').unlink()
    assert _main(root, *args) == 1
    assert 'run.input.cameras: file not found' in capsys.readouterr().out
    assert not (root / 'output').exists()


@pytest.mark.parametrize(('command', 'flags', 'message'), [
    ('run', ('--live',), 'require --modal'),
    ('run', ('--minutes', '10'), 'require --modal'),
    ('run', ('--modal', '--gpus', '0'), 'GPU index is fixed to 0'),
    ('run', ('--modal', '--runtime', 'local'), 'Modal does not use a local runtime profile'),
    ('check-config', ('--modal', '--runtime', 'local'), 'Modal does not use a local runtime profile'),
    ('check-config', ('--modal',), 'requires --config'),
])
def test_modal_switches_reject_inapplicable_settings(project, offline_only, capsys, command, flags, message):
    root, run = project
    args = ('--config', run) if command == 'run' else ()
    assert _main(root, command, *args, *flags) == 1
    assert message in capsys.readouterr().err
    assert not (root / 'output').exists()


@pytest.mark.parametrize('mode', ['smoke', 'run'])
@pytest.mark.parametrize(('flags', 'message'), [
    (('--live', '--dry-run'), 'not allowed with argument'),
    (('--minutes', '0'), 'invalid choice'), (('--minutes', '11'), 'invalid choice'),
    (('--minutes', '1.5'), 'invalid int value'),
])
def test_modal_commands_reject_conflicting_execution_and_invalid_budgets(project, offline_only, capsys, mode, flags, message):
    root, run = project
    args = ('run', '--modal', '--config', run) if mode == 'run' else ('modal-smoke', '--out', root / 'output')
    with pytest.raises(SystemExit) as exc:
        _main(root, *args, *flags)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not (root / 'output').exists()


@pytest.mark.parametrize('mode', ['smoke', 'run'])
@pytest.mark.parametrize(('consent', 'message'), [('N', 'ACCEPT_EULA=Y'), ('Y', 'aha3d[modal]')])
def test_modal_live_preflight_happens_before_writes_and_model(project, monkeypatch, capsys, mode, consent, message):
    root, run = project
    monkeypatch.setenv('ACCEPT_EULA', consent)
    monkeypatch.setitem(sys.modules, 'modal', None)
    monkeypatch.setattr(cli, '_load_inputs', _unexpected)
    monkeypatch.setattr(controller, '_thread', _unexpected)
    args = ('run', '--modal', '--config', run) if mode == 'run' else ('modal-smoke', '--out', root / 'output')
    assert _main(root, *args, '--live') == 1
    assert message in capsys.readouterr().err
    assert not (root / 'output').exists()


@pytest.fixture
def fake_cloud(monkeypatch):
    """Keep the real ModalRenderer and replace only its SDK transport."""
    jobs, files, lifecycle = [], {}, []

    @contextmanager
    def app_run():
        lifecycle.append('app entered')
        try:
            yield 'test app'
        finally:
            lifecycle.append('app exited')

    def box_exec(*args):
        if args[0] != 'mv':
            return SimpleNamespace(poll=lambda: None)
        _, pending, _ = args
        job = json.loads(files.pop(pending))
        jobs.append(job)
        request = smoke.smoke_request() if job is None else job
        directory = Path(f'/tmp/aha3d-results/{len(jobs)}')
        scene = str(directory / 'scene.usda')
        files[scene] = b'#usda 1.0\n'
        receipt = dict(revision=request['revision'], scene=scene, renders=[])
        for view in request['views']:
            path = str(directory / f"view_{view['slot']}.png")
            with BytesIO() as data:
                Image.new('RGB', (view['width'], view['height']), (len(jobs) * 5, 40, 100)).save(data, format='PNG')
                files[path] = data.getvalue()
            receipt['renders'].append(dict(slot=view['slot'], path=path))
        if job is None:
            edited = str(directory / 'scene_edited.usda')
            files[edited] = files[scene]
            receipt.update(status='ok', edited_scene=edited, reprojection_errors_px={
                str(view['slot']): {'red': 0.1, 'blue': 0.3} for view in request['views']
            })
        files[str(directory / 'kit_receipt.json')] = json.dumps(receipt).encode()
        return SimpleNamespace(wait=lambda: 0)

    box = SimpleNamespace(
        exec=box_exec, terminate=Mock(side_effect=lambda **_: lifecycle.append('sandbox terminated')),
        filesystem=SimpleNamespace(copy_from_local=Mock(), read_bytes=files.__getitem__,
                                   write_text=lambda value, path: files.__setitem__(path, value)),
    )
    create = Mock(return_value=box)
    sdk = SimpleNamespace(
        __version__='1.7.0', Sandbox=SimpleNamespace(create=create),
        App=lambda _: SimpleNamespace(run=app_run), Image=SimpleNamespace(from_registry=lambda *a, **k: 'test image'),
        exception=SimpleNamespace(SandboxTimeoutError=type('SandboxTimeoutError', (Exception,), {}),
                                  SandboxFilesystemNotFoundError=KeyError),
    )
    monkeypatch.setitem(sys.modules, 'modal', sdk)
    monkeypatch.setenv('ACCEPT_EULA', 'Y')
    return SimpleNamespace(jobs=jobs, lifecycle=lifecycle, create=create, terminate=box.terminate)


def test_modal_live_smoke_prints_local_artifacts_and_cleans_up(tmp_path, fake_cloud, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(controller, '_thread', _unexpected)
    assert _main(tmp_path, 'modal-smoke', '--out', 'smoke', '--live', '--minutes', 1) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'ok' and fake_cloud.jobs == [None]
    for artifact in [result['scene'], result['edited_scene'], *(view['path'] for view in result['renders'])]:
        path = Path(artifact)
        assert path.parent == tmp_path / 'smoke' and path.is_file()
    assert result['reprojection_errors_px']['7'] == {'red': 0.1, 'blue': 0.3}
    fake_cloud.create.assert_called_once()
    assert fake_cloud.create.call_args.kwargs['timeout'] == 60
    fake_cloud.terminate.assert_called_once_with(wait=True)
    assert fake_cloud.lifecycle == ['app entered', 'sandbox terminated', 'app exited']


@pytest.mark.parametrize('link', [False, True])
def test_modal_smoke_never_reuses_output(tmp_path, offline_only, capsys, link):
    out = tmp_path / 'smoke'
    if link:
        out.symlink_to(tmp_path / 'missing', target_is_directory=True)
    else:
        out.mkdir()
        (out / 'preserve').touch()
    for flags in ([], ['--live']):
        assert _main(tmp_path, 'modal-smoke', '--out', out, *flags) == 1
        assert 'new directory' in capsys.readouterr().err
    if link:
        assert out.is_symlink() and not (tmp_path / 'missing').exists()
    else:
        assert (out / 'preserve').exists()


def test_modal_smoke_handles_sdk_failure_without_raw_details(tmp_path, fake_cloud, capsys):
    fake_cloud.create.side_effect = RuntimeError('internal SDK detail')
    assert _main(tmp_path, 'modal-smoke', '--out', tmp_path / 'smoke', '--live') == 1
    error = capsys.readouterr().err
    assert 'check Modal authentication' in error and 'internal SDK detail' not in error
    assert fake_cloud.lifecycle == ['app entered', 'app exited']
    assert not list((tmp_path / 'smoke').iterdir())


def test_modal_live_run_uses_renderer_evaluate_in_real_controller(project, fake_cloud, monkeypatch, capsys):
    root, run = project
    photo = (root / 'source.png').read_bytes()
    scene = {'objects': [{'id': 'chair', 'shape': 'box', 'center': [0, 0, 4], 'size': [1, 1, 1]}],
             'lights': [{'id': 'fill', 'type': 'dome', 'intensity': 1000}]}
    revised = dict(scene, objects=[dict(scene['objects'][0], center=[0, 0.25, 4])])
    decisions = {
        'geometry_proposal': scene,
        'geometry_review_r001': dict(selected_revision='r001', reason='Align the chair', next_scene=revised),
        'geometry_review_r002': dict(selected_revision='r002', reason='Better alignment', next_scene=None),
    }
    turns = []

    def offline_turn(thread, directory, record, text, attached):
        name = record['name']
        record['attempts'].append({})
        turns.append(name)
        assert thread.state['transport'] == 'app-server'
        if name == 'geometry_proposal':
            fake_cloud.create.assert_not_called()
            assert [Path(path).name for path in attached] == ['photo_0.png']
        else:
            fake_cloud.create.assert_called_once()
            assert all(Path(path).name == 'comparison_0.png' and Path(path).is_file() for path in attached)
        return json.dumps(dict(decision_kind=name, payload_json=json.dumps(decisions[name])))

    monkeypatch.setattr(controller._DecisionThread, '_turn', offline_turn)
    assert _main(root, 'run', '--config', run, '--modal', '--live', '--stage', 'geometry', '--minutes', 3) == 0
    result = json.loads(capsys.readouterr().out)
    assert turns == list(decisions)
    assert result == json.loads((root / 'output/isaac/result.json').read_text())
    assert result['status'] == 'ok' and result['revision'] == 'r002'
    assert Path(result['scene']) == root / 'output/isaac/r002/scene.usda'
    assert result['evidence'][0]['source_frame'] == 12
    assert result['evidence'][0]['rgb_mae'] == round(10 / 765, 6)
    assert [job['revision'] for job in fake_cloud.jobs] == ['r001', 'r002']
    assert [job['scene'] for job in fake_cloud.jobs] == [scene, revised]
    for job in fake_cloud.jobs:
        assert set(job) == {'revision', 'scene', 'views'}
        assert set(job['views'][0]) == {'slot', 'width', 'height', 'K', 'c2w'}
    fake_cloud.create.assert_called_once()
    assert fake_cloud.create.call_args.kwargs['timeout'] == 180
    assert fake_cloud.lifecycle == ['app entered', 'sandbox terminated', 'app exited']
    assert (root / 'source.png').read_bytes() == photo
