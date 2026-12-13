"""Exercise the Modal CLI without a Kit installation, cloud access, or model calls."""
import builtins
import json
import os
import signal
import sys
import time
from collections import deque
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from aha3d import cli
from aha3d.engine import decision
from aha3d.isaac import controller, modal_runner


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


@pytest.mark.parametrize('missing', [True, False])
def test_modal_live_run_verifies_authentication_before_setup_or_model(project, fake_modal, monkeypatch, capsys, missing):
    root, run = project
    check = fake_modal.sdk.Client.from_env if missing else fake_modal.client.hello
    check.side_effect = RuntimeError('private SDK detail')
    monkeypatch.setattr(cli, '_load_inputs', _unexpected)
    monkeypatch.setattr(controller, '_thread', _unexpected)
    assert _main(root, 'run', '--config', run, '--modal', '--live') == 1
    error = capsys.readouterr().err
    assert 'verify Modal authentication' in error and 'private SDK detail' not in error
    check.assert_called_once_with()
    fake_modal.sdk.App.assert_not_called()
    fake_modal.sdk.Image.from_registry.assert_not_called()
    fake_modal.sdk.Sandbox.create.assert_not_called()
    assert not (root / 'output').exists()


@pytest.mark.parametrize('operation', ['from_env', 'hello'])
def test_modal_live_authentication_has_its_own_host_timeout(project, fake_modal, monkeypatch, capsys, operation):
    root, run = project
    monkeypatch.setattr(modal_runner, '_AUTH_WAIT_SECONDS', 0.05)
    check = fake_modal.sdk.Client.from_env if operation == 'from_env' else fake_modal.client.hello
    check.side_effect = lambda: time.sleep(3)
    monkeypatch.setattr(cli, '_load_inputs', _unexpected)
    started = time.monotonic()
    assert _main(root, 'run', '--config', run, '--modal', '--live', '--minutes', 1) == 1
    assert time.monotonic() - started < 2
    assert 'verify Modal authentication' in capsys.readouterr().err
    check.assert_called_once_with()
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
    assert not fake_modal.events and not (root / 'output').exists()


def test_modal_live_smoke_prints_local_artifacts_and_cleans_up(tmp_path, fake_modal, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(controller, '_thread', _unexpected)
    assert _main(tmp_path, 'modal-smoke', '--out', 'smoke', '--live', '--minutes', 1) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'ok' and fake_modal.jobs == [None]
    for artifact in [result['scene'], result['edited_scene'], *(view['path'] for view in result['renders'])]:
        path = Path(artifact)
        assert path.parent == tmp_path / 'smoke' and path.is_file()
    assert result['reprojection_errors_px']['7'] == {'red': 0.1, 'blue': 0.25}
    fake_modal.sdk.Sandbox.create.assert_called_once()
    assert fake_modal.sdk.Sandbox.create.call_args.kwargs['timeout'] == 60
    assert fake_modal.events == ['app entered', 'sandbox terminated', 'app exited']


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


def test_modal_smoke_handles_sdk_failure_without_raw_details(tmp_path, fake_modal, capsys):
    fake_modal.sdk.Sandbox.create.side_effect = RuntimeError('internal SDK detail')
    assert _main(tmp_path, 'modal-smoke', '--out', tmp_path / 'smoke', '--live') == 1
    error = capsys.readouterr().err
    assert 'check Modal authentication' in error and 'internal SDK detail' not in error
    fake_modal.sdk.Sandbox.create.assert_called_once()
    assert fake_modal.events == ['app entered', 'app exited']
    assert not list((tmp_path / 'smoke').iterdir())


def test_modal_live_run_uses_renderer_evaluate_in_real_controller(project, fake_modal, monkeypatch, capsys):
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

    def offline_turn(thread, directory, record, text, attached, *, before_dispatch=None):
        name = record['name']
        record['attempts'].append({})
        turns.append(name)
        assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
        assert signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
        assert thread.state['transport'] == 'app-server'
        if name == 'geometry_proposal':
            fake_modal.sdk.Client.from_env.assert_called_once_with()
            fake_modal.client.hello.assert_called_once_with()
            fake_modal.sdk.App.assert_not_called()
            fake_modal.sdk.Image.from_registry.assert_not_called()
            fake_modal.sdk.Sandbox.create.assert_not_called()
            assert [Path(path).name for path in attached] == ['photo_0.png']
        else:
            fake_modal.sdk.Sandbox.create.assert_called_once()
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
    assert [job['revision'] for job in fake_modal.jobs] == ['r001', 'r002']
    assert [job['scene'] for job in fake_modal.jobs] == [scene, revised]
    for job in fake_modal.jobs:
        assert set(job) == {'revision', 'scene', 'views'}
        assert set(job['views'][0]) == {'slot', 'width', 'height', 'K', 'c2w'}
    fake_modal.sdk.Sandbox.create.assert_called_once()
    assert fake_modal.sdk.Sandbox.create.call_args.kwargs['timeout'] == 180
    assert fake_modal.events == ['app entered', 'sandbox terminated', 'app exited']
    assert (root / 'source.png').read_bytes() == photo


@pytest.mark.parametrize('expiry', [
    'geometry review', 'before proposal', 'startup', 'transport prep', 'retry', 'correction', 'appearance review',
])
def test_modal_expiry_vetoes_each_appearance_proposal_dispatch_but_not_review(
        project, fake_modal, monkeypatch, capsys, expiry):
    root, run = project
    clock = [0]
    monkeypatch.setattr(modal_runner, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(decision, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: clock.__setitem__(0, 60)))
    scene = {'objects': [{'id': 'chair', 'shape': 'box', 'center': [0, 0, 4], 'size': [1, 1, 1]}],
             'lights': [{'id': 'fill', 'type': 'dome', 'intensity': 1000}]}
    decisions = {'geometry_proposal': scene,
                 'geometry_review_r001': dict(selected_revision='r001', reason='Good alignment', next_scene=None),
                 'appearance_proposal': dict(materials=[dict(id='chair', color=[0.1, 0.2, 0.3], roughness=0.8,
                                                            metallic=0)], lights=scene['lights']),
                 'appearance_review': dict(selected_revision='r002', reason='Better color')}
    turns = []

    def offline_session(thread):
        # Exercise Thread._app_turn and AppServer.turn, but do not launch Codex or make any requests.
        name = thread.state['calls'][-1]['name']
        if expiry == 'startup' and name == 'appearance_proposal':
            clock[0] = 60
        if (expiry, name) in [('geometry review', 'geometry_review_r001'), ('appearance review', 'appearance_review')]:
            clock[0] = 60

        replies = deque()

        def log(direction, message):
            if expiry == 'transport prep' and name == 'appearance_proposal':
                clock[0] = 60

        def write(packet):
            request = json.loads(packet)
            assert request['method'] == 'turn/start'
            turns.append(name)
            if name == 'appearance_proposal':
                assert clock[0] < 60
            identity = str(len(turns))
            turn = dict(id=identity, status='completed')
            replies.append(dict(method='turn/started', params=dict(turn=turn)))
            if name == 'appearance_proposal' and expiry == 'retry':
                turn.update(status='failed', error=dict(message='at capacity'))
            else:
                payload = decisions[name]
                if name == 'appearance_proposal' and expiry == 'correction':
                    payload = {}  # Completed turn, but its invalid answer would require a correction.
                    clock[0] = 60
                text = json.dumps(dict(decision_kind=name, payload_json=json.dumps(payload)))
                replies.append(dict(method='item/completed', params=dict(turnId=identity,
                                                                          item=dict(type='agentMessage', text=text))))
            if name == 'geometry_review_r001' and expiry == 'before proposal':
                clock[0] = 60
            replies.append(dict(method='turn/completed', params=dict(turn=turn)))
            replies.append(dict(id=request['id'], result=dict(turn=turn)))

        server = object.__new__(decision.AppServer)
        server.ids = count(1)
        server.log = log
        server.process = SimpleNamespace(stdin=SimpleNamespace(write=write, flush=lambda: None))
        server.read = lambda _: replies.popleft()
        return server

    monkeypatch.setattr(controller._DecisionThread, 'session', offline_session)
    stage = 'geometry' if expiry == 'geometry review' else 'all'
    status = _main(root, 'run', '--config', run, '--modal', '--live', '--minutes', 1, '--rounds', 0, '--stage', stage)
    expected_turns = 4 if expiry == 'appearance review' else 3 if expiry in ('retry', 'correction') else 2
    assert turns == list(decisions)[:expected_turns]
    assert [job['revision'] for job in fake_modal.jobs] == (['r001', 'r002'] if expiry == 'appearance review' else ['r001'])
    assert fake_modal.events == ['app entered', 'sandbox terminated', 'app exited']
    response = capsys.readouterr()
    if expiry in ('geometry review', 'appearance review'):
        assert status == 0
        assert json.loads(response.out)['revision'] == ('r002' if expiry == 'appearance review' else 'r001')
    else:
        assert status == 1 and 'shared 1-minute' in response.err
        assert not (root / 'output/isaac/result.json').exists()
