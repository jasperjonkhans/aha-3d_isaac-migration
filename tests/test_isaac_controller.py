import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aha3d.engine.decision import DecisionError
from aha3d.isaac import controller
from aha3d.isaac.evidence import prepare_views, reference_measurements
from aha3d.video_input.fixed_inputs import Inputs

SCENE = {
    'objects': [{'id': 'floor', 'shape': 'box', 'center': [0, 0, -0.05], 'size': [5, 5, 0.1]},
                {'id': 'chair', 'shape': 'mesh', 'center': [1, 0, 0.6], 'size': [0.5, 0.5, 1.2],
                 'vertices': [[0, 0, 0], [0.5, 0.5, 0], [0, 0, 0.5]], 'faces': [[0, 1, 2]]}],
    'lights': [{'id': 'ambient', 'type': 'dome', 'intensity': 500}],
}
LOOK = {
    'materials': [{'id': id_, 'color': [0.25, 0.7, 0.4], 'roughness': 0.8, 'metallic': 0.0}
                  for id_ in ('floor', 'chair')],
    'lights': [{'id': 'window', 'type': 'rect', 'intensity': 1000, 'center': [0, 0, 2]}],
}


def make_inputs(tmp_path, count=2, size=(160, 90)):
    directory = tmp_path / 'input'
    directory.mkdir()
    frames, cameras = [], []
    for i in range(count):
        path = directory / f'frame_{i}.png'
        Image.new('RGB', size, (20 + i, 40, 100)).save(path)
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        pose[0, 3] = i / 2
        source_frame = 10 + i * 5
        frames.append(dict(source_frame=source_frame, path=path.name))
        cameras.append(dict(source_frame=source_frame, c2w=pose.tolist(),
                            intrinsics_source=[[120+i, 0, 70], [0, 128, 40], [0, 0, 1]]))
    frames_path, cameras_path = directory / 'frames.json', directory / 'cameras.json'
    frames_path.write_text(json.dumps(dict(size_wh=size, frames=frames)))
    cameras_path.write_text(json.dumps(dict(calibration_mode='per_frame', world_transform=np.eye(4).tolist(), frames=cameras)))
    return Inputs(frames_path, cameras_path)


def fake_runner(monkeypatch, responses=None):
    calls = []

    def evaluate(request, directory, *, isaac_python, gpu):
        assert directory.is_absolute() and directory.is_dir()
        assert {file.name for file in directory.iterdir()} == {'proposal.json'}
        assert directory.name == request['revision'] and (isaac_python, gpu) == ('isaac-python', 2)
        assert not any('path' in view or 'photo' in view for view in request['views'])
        calls.append(copy.deepcopy(request))
        scene = directory / 'scene.usda'
        scene.write_text('#usda 1.0\n')
        renders = []
        for view in reversed(request['views']):
            slot = view['slot']
            path = directory / f'view_{slot}.png'
            Image.new('RGB', (view['width'], view['height']), (len(calls)*5, slot, 25)).save(path)
            renders.append(dict(slot=slot, path=str(path)))
        receipt = dict(revision=request['revision'], scene=str(scene), renders=renders)
        return responses(receipt) if responses else receipt

    monkeypatch.setattr(controller, '_evaluate', evaluate)
    return calls


def fake_transport(monkeypatch, decisions):
    """Keep the real Thread, ask_payload, review schemas and disk ledger; no Codex process."""
    calls, closed = [], []
    real_close = controller._DecisionThread.close

    def turn(thread, directory, record, text, attached, *, before_dispatch=None):
        assert before_dispatch is None
        record['attempts'].append({})
        name = record['name']
        calls.append(dict(name=name, prompt=text, images=list(map(Path, attached)), thread=thread))
        decision = decisions[name]
        if isinstance(decision, Exception):
            raise decision
        return json.dumps(dict(decision_kind=name, payload_json=json.dumps(decision)))

    def close(thread):
        closed.append(thread.directory.name)
        real_close(thread)

    monkeypatch.setattr(controller._DecisionThread, '_turn', turn)
    monkeypatch.setattr(controller._DecisionThread, 'close', close)
    return calls, closed


def reconstruct(inputs, out, *, geometry=None, appearance=None, reference=None):
    return controller.reconstruct(inputs, out, isaac_python='isaac-python', gpu=2,
                                  geometry={} if geometry is None else geometry,
                                  appearance={} if appearance is None else appearance, reference=reference)


def test_reconstruct_selects_reviewed_revisions_and_preserves_geometry(monkeypatch, tmp_path):
    inputs = make_inputs(tmp_path, count=7, size=(1280, 720))
    source_before = Path(inputs.frames[0]['path']).read_bytes()
    altered = copy.deepcopy(SCENE)
    altered['objects'][1]['center'] = [1.5, 0, 0.6]
    decisions, closed = fake_transport(monkeypatch, {
        'geometry_proposal': SCENE,
        'geometry_review_r001': dict(selected_revision='r001', reason='Chair slightly misaligned', next_scene=altered),
        'geometry_review_r002': dict(selected_revision='r001', reason='Initial chair is closer', next_scene=None),
        'appearance_proposal': LOOK,
        'appearance_review': dict(selected_revision='r003', reason='Color match'),
    })
    requests = fake_runner(monkeypatch)
    out = tmp_path / 'out'
    result = reconstruct(inputs, out, geometry={'model': 'geometry-test', 'reasoning_effort': 'low',
                                              'object_coverage': 'main', 'task_instructions': 'Keep the floor.'},
                         appearance={'model': 'appearance-test', 'reasoning_effort': 'medium'})
    assert result == json.loads((out / 'isaac/result.json').read_text())
    assert result['status'] == 'ok' and result['geometry_revision'] == 'r001' and result['revision'] == 'r003'
    assert Path(result['scene']).relative_to(out).as_posix() == 'isaac/r003/scene.usda'
    assert [r['revision'] for r in result['revisions']] == ['r001', 'r002', 'r003']
    assert [call['name'] for call in decisions] == ['geometry_proposal', 'geometry_review_r001',
                                                    'geometry_review_r002', 'appearance_proposal', 'appearance_review']
    assert closed == ['geometry_decisions', 'appearance_decisions']
    for call, model, effort in ((decisions[0], 'geometry-test', 'low'), (decisions[-1], 'appearance-test', 'medium')):
        thread = call['thread']
        assert (thread.state['model'], thread.state['effort']) == (model, effort)
        assert thread.state['transport'] == 'app-server' and thread.sandbox == 'read-only'
        assert 'shell_tool' in thread.disable and 'web_search="disabled"' in thread.config()
        assert 'Use no tools' in call['prompt']
    assert 'Focus on major furniture' in decisions[0]['prompt'] and 'Keep the floor.' in decisions[0]['prompt']
    assert [v['slot'] for v in requests[0]['views']] == [0, 1, 3, 4, 6]
    assert requests[0]['views'][0] == dict(slot=0, width=960, height=540,
                                          K=[[90, 0, 52.375], [0, 96, 29.875], [0, 0, 1]],
                                          c2w=inputs.pose(0).tolist())
    assert all(r['views'] == requests[0]['views'] for r in requests)
    assert requests[1]['scene'] == altered
    for original, after, material in zip(SCENE['objects'], requests[2]['scene']['objects'], LOOK['materials']):
        assert after == original | material
    assert requests[2]['scene']['lights'] == LOOK['lights']
    reviewed = [[p.parent.name for p in call['images']] for call in decisions]
    assert reviewed == [['source']*5, ['r001']*5, ['r001']*5 + ['r002']*5, ['r001']*5, ['r001']*5 + ['r003']*5]
    assert Path(inputs.frames[0]['path']).read_bytes() == source_before
    evidence = result['evidence'][0]
    assert evidence['source_frame'] == 10 and evidence['rgb_mae'] == round((5+40+75)/765, 6)
    with Image.open(evidence['comparison']) as sheet:
        assert sheet.size == (2880, 564)
        assert sheet.getpixel((1, 25)) == (20, 40, 100)
        assert sheet.getpixel((961, 25)) == (15, 0, 25)
        assert sheet.getpixel((1921, 25)) == (10, 80, 150)
    with pytest.raises(FileExistsError):
        reconstruct(inputs, out)
    assert len(requests) == 3


def test_pi3x_intrinsics_preserve_pixel_centers_across_both_resizes(tmp_path):
    inputs = make_inputs(tmp_path, size=(1280, 720))
    data = inputs.cameras
    data['processed_size_wh'] = [560, 322]
    first, second = data['frames']
    first.pop('intrinsics_source')
    first['intrinsics'] = [[420, 0, 251.5], [0, 322, 120.25], [0, 0, 1]]
    second['intrinsics'] = first['intrinsics']
    inputs.cameras_path.write_text(json.dumps(data))
    inputs = Inputs(inputs.frames_path, inputs.cameras_path)
    np.testing.assert_allclose(inputs.K(0), [[960, 0, 575.5], [0, 720, 269.5], [0, 0, 1]])
    np.testing.assert_array_equal(inputs.K(1), second['intrinsics_source'])
    views, _ = prepare_views(inputs, tmp_path / 'photos')
    assert (views[0]['width'], views[0]['height']) == (960, 540)
    np.testing.assert_allclose(views[0]['K'], [[720, 0, 431.5], [0, 540, 202], [0, 0, 1]])
    del data['calibration_mode']
    inputs.cameras_path.write_text(json.dumps(data))
    inferred = Inputs(inputs.frames_path, inputs.cameras_path)
    for slot in (0, 1):
        np.testing.assert_array_equal(inferred.K(slot), inputs.K(slot))


@pytest.mark.parametrize(('field', 'row', 'column', 'value', 'error'), [
    ('intrinsics_source', 0, 1, 1e-9, 'no skew'),
    ('intrinsics_source', 1, 0, -1e-9, 'no skew'),
    ('intrinsics_source', 2, 0, 1e-9, 'intrinsics'),
    ('intrinsics_source', 0, 0, True, 'numeric'),
    ('c2w', 3, 0, 1e-9, 'rigid camera pose'),
    ('c2w', 0, 3, '1.0', 'numeric'),
    ('c2w', 0, 3, 1e100, 'float range'),
    ('intrinsics_source', 0, 2, 50_000, 'overscan'),
])
def test_invalid_unsampled_camera_fails_before_model(monkeypatch, tmp_path, field, row, column, value, error):
    inputs = make_inputs(tmp_path, count=7)
    # Slot 2 is outside the five review views [0, 1, 3, 4, 6].
    inputs.cameras['frames'][2][field][row][column] = value
    inputs.cameras_path.write_text(json.dumps(inputs.cameras))
    calls, _ = fake_transport(monkeypatch, {})
    with pytest.raises(ValueError, match=error):
        reconstruct(Inputs(inputs.frames_path, inputs.cameras_path), tmp_path / 'out')
    assert not calls


@pytest.mark.parametrize('size', [None, [0, 32], [64], [True, 16]])
def test_invalid_pi3x_raster_is_rejected(tmp_path, size):
    inputs = make_inputs(tmp_path)
    inputs.cameras['processed_size_wh'] = size
    first = inputs.cameras['frames'][0]
    first['intrinsics'] = first.pop('intrinsics_source')
    inputs.cameras_path.write_text(json.dumps(inputs.cameras))
    with pytest.raises(ValueError, match='processed_size_wh'):
        Inputs(inputs.frames_path, inputs.cameras_path)


@pytest.mark.parametrize(('kind', 'payload'), [
    ('manifest', {'frames': None}), ('cameras', {'frames': [None]}), ('cameras', []),
    ('manifest', {'frames': [{}], 'size_wh': None}),
])
def test_malformed_input_documents_fail_cleanly(tmp_path, kind, payload):
    inputs = make_inputs(tmp_path)
    path = inputs.frames_path if kind == 'manifest' else inputs.cameras_path
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='frames|raster'):
        Inputs(inputs.frames_path, inputs.cameras_path)


def test_pi3x_evidence_and_geometry_only_zero_rounds(monkeypatch, tmp_path):
    inputs = make_inputs(tmp_path)
    reference = tmp_path / 'reference_samples.npz'
    np.savez(reference, vertices=[[0, 2, 0], [0.5, 3, 0], [99, 2, 0]], frame_slot=[0, 1, 0], frame_indices=[10, 15],
             world_transform=np.eye(4))
    decisions, closed = fake_transport(monkeypatch, {
        'geometry_proposal': SCENE,
        'geometry_review_r001': dict(selected_revision='r001', reason='Supported', next_scene=None),
    })
    requests = fake_runner(monkeypatch)
    out = tmp_path / 'out'
    result = reconstruct(inputs, out, geometry={'max_refinement_rounds': 0}, appearance={'enabled': False},
                         reference=reference)
    assert result['revision'] == 'r001' and len(requests) == 1 and closed == ['geometry_decisions']
    pi3x = json.loads(Path(result['observations']).read_text())['pi3x']
    assert pi3x[0]['cells'] == [dict(cell_xy=[2, 1], count=1, median_world_xyz_m=[0, 2, 0],
                                    depth_p10_p50_p90_m=[2, 2, 2])]
    assert pi3x[1]['cells'][0]['depth_p10_p50_p90_m'] == [3, 3, 3]
    assert '"depth_p10_p50_p90_m":[2.0,2.0,2.0]' in decisions[0]['prompt']


def test_partial_reference_uses_pixel_edges_and_world_vertices(tmp_path):
    inputs = make_inputs(tmp_path, size=(120, 80))
    del inputs.cameras['world_transform']
    views, _ = prepare_views(inputs, tmp_path / 'photos')
    # These are pixel-center coordinates. The first is inside the left edge, the
    # second crosses into the next grid cell, and the third is outside the right edge.
    pixels = np.array([[-0.25, 0, 1], [19.75, 19.75, 1], [119.75, 20, 1]])
    camera = pixels @ np.linalg.inv(inputs.K(1)).T * 2
    pose = inputs.pose(1)
    vertices = camera @ pose[:3, :3].T + pose[:3, 3]
    transform = np.eye(4)
    transform[0, 3] = 100
    reference = tmp_path / 'samples.npz'
    np.savez(reference, vertices=vertices, frame_slot=[0, 0, 0], frame_indices=[15], world_transform=transform)
    first, second = reference_measurements(reference, views, inputs)
    assert first['cells'] == []
    assert [row['cell_xy'] for row in second['cells']] == [[0, 0], [1, 1]]
    assert second['cells'][0]['median_world_xyz_m'] == vertices[0].round(3).tolist()
    assert second['cells'][0]['depth_p10_p50_p90_m'] == [2, 2, 2]


@pytest.mark.parametrize(('metadata', 'error'), [
    ({'frame_indices': [99]}, 'do not match any source frame'),
    ({'world_transform': np.eye(3)}, '4x4 world transform'),
    ({'world_transform': np.full((4, 4), np.nan)}, 'finite'),
])
def test_unrelated_or_malformed_reference_stops_before_model(monkeypatch, tmp_path, metadata, error):
    reference = tmp_path / 'samples.npz'
    np.savez(reference, vertices=[[0, 2, 0]], frame_slot=[0], **({'frame_indices': [10]} | metadata))
    calls, _ = fake_transport(monkeypatch, {})
    with pytest.raises(ValueError, match=error):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out', reference=reference)
    assert not calls


@pytest.mark.parametrize('bad_reference', ['empty', 'array', 'missing_keys'])
def test_invalid_sample_archive_fails_cleanly(monkeypatch, tmp_path, bad_reference):
    reference = tmp_path / 'samples.npz'
    with reference.open('wb') as stream:
        if bad_reference == 'array':
            np.save(stream, np.zeros(3))
        elif bad_reference == 'missing_keys':
            np.savez(stream, points=np.zeros(3))
    calls, _ = fake_transport(monkeypatch, {})
    with pytest.raises(ValueError, match='reference NPZ'):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out', reference=reference)
    assert not calls


def test_misaligned_reference_is_rejected_before_decisions(monkeypatch, tmp_path):
    inputs = make_inputs(tmp_path)
    reference = tmp_path / 'reference_samples.npz'
    transform = np.eye(4)
    transform[0, 3] = 4
    np.savez(reference, vertices=[[0, 2, 0]], frame_slot=[0], frame_indices=[10], world_transform=transform)
    calls, _ = fake_transport(monkeypatch, {})
    with pytest.raises(ValueError, match='reference and camera world transforms differ'):
        reconstruct(inputs, tmp_path / 'out', reference=reference)
    assert not calls


@pytest.mark.parametrize('bad_scene', ['command', 'id', 'mesh', 'nan'])
def test_invalid_model_scene_is_never_sent_to_runner(monkeypatch, tmp_path, bad_scene):
    scene = copy.deepcopy(SCENE)
    if bad_scene == 'command':
        scene['objects'][0]['command'] = 'echo unexpected'
    elif bad_scene == 'id':
        scene['objects'][0]['id'] = '../not_valid'
    elif bad_scene == 'mesh':
        scene['objects'][1]['faces'] = [[0, 1, 6]]
    else:
        scene['objects'][0]['center'][0] = float('nan')
    turns, closed = fake_transport(monkeypatch, {'geometry_proposal': scene})
    requests = fake_runner(monkeypatch)
    with pytest.raises(DecisionError, match='geometry_proposal rejected after 1 correction'):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out')
    assert not requests and len(turns) == 2 and closed == ['geometry_decisions']
    assert not (tmp_path / 'out/isaac/result.json').exists()


@pytest.mark.parametrize('bad_receipt', ['revision', 'slots', 'raster', 'color', 'escaped'])
def test_invalid_receipt_is_never_reviewed(monkeypatch, tmp_path, bad_receipt):
    outside = tmp_path / 'other.png'
    Image.new('RGB', (160, 90)).save(outside)

    def corrupt(receipt):
        if bad_receipt == 'revision':
            receipt['revision'] = 'r999'
        elif bad_receipt == 'slots':
            receipt['renders'].append(receipt['renders'][0])
        elif bad_receipt in ('raster', 'color'):
            Image.new('RGB' if bad_receipt == 'raster' else 'L', (1, 1) if bad_receipt == 'raster' else (160, 90)).save(
                receipt['renders'][0]['path'])
        else:
            receipt['renders'][0]['path'] = str(outside)
        return receipt

    turns, closed = fake_transport(monkeypatch, {'geometry_proposal': SCENE})
    fake_runner(monkeypatch, corrupt)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='Isaac (receipt|render)'):
        reconstruct(make_inputs(tmp_path), out)
    assert [call['name'] for call in turns] == ['geometry_proposal'] and closed == ['geometry_decisions']
    assert (out / 'isaac/r001/proposal.json').is_file() and not (out / 'isaac/result.json').exists()


def test_appearance_cannot_change_geometry(monkeypatch, tmp_path):
    look = copy.deepcopy(LOOK)
    look['materials'][1]['id'] = 'new_chair'
    turns, closed = fake_transport(monkeypatch, {
        'geometry_proposal': SCENE,
        'geometry_review_r001': dict(selected_revision='r001', reason='Good enough', next_scene=None),
        'appearance_proposal': look,
    })
    requests = fake_runner(monkeypatch)
    with pytest.raises(DecisionError, match='exactly one material record per existing object ID'):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out')
    assert len(requests) == 1 and closed == ['geometry_decisions', 'appearance_decisions']
    assert [call['name'] for call in turns][-2:] == ['appearance_proposal', 'appearance_proposal']


@pytest.mark.parametrize('review', [dict(selected_revision='r002', next_scene=None),
                                    dict(selected_revision='r001', next_scene=SCENE)])
def test_geometry_review_cannot_select_unrendered_or_exceed_cap(monkeypatch, tmp_path, review):
    fake_transport(monkeypatch, {'geometry_proposal': SCENE, 'geometry_review_r001': dict(reason='Try it', **review)})
    requests = fake_runner(monkeypatch)
    with pytest.raises(DecisionError, match='geometry_review_r001 rejected'):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out', geometry={'max_refinement_rounds': 0})
    assert len(requests) == 1


def test_geometry_early_stop_and_appearance_can_keep_baseline(monkeypatch, tmp_path):
    fake_transport(monkeypatch, {
        'geometry_proposal': SCENE,
        'geometry_review_r001': dict(selected_revision='r001', reason='Good enough', next_scene=None),
        'appearance_proposal': LOOK,
        'appearance_review': dict(selected_revision='r001', reason='Baseline closer'),
    })
    requests = fake_runner(monkeypatch)
    result = reconstruct(make_inputs(tmp_path), tmp_path / 'out', geometry={'max_refinement_rounds': 5})
    assert len(requests) == 2 and result['revision'] == result['geometry_revision'] == 'r001'
    assert Path(result['evidence'][0]['comparison']).parent == Path(result['scene']).parent


def test_transport_failure_is_propagated_without_scene(monkeypatch, tmp_path):
    _, closed = fake_transport(monkeypatch, {'geometry_proposal': RuntimeError('transport unavailable')})
    requests = fake_runner(monkeypatch)
    with pytest.raises(RuntimeError, match='transport unavailable'):
        reconstruct(make_inputs(tmp_path), tmp_path / 'out')
    assert not requests and closed == ['geometry_decisions']


@pytest.mark.parametrize('geometry,appearance', [({'coverage_mode': 'parallel'}, {}), ({'enabled': False}, {}),
                                               ({'max_refinement_rounds': True}, {}), ({'shell_stage': {}}, {}),
                                               ({}, {'mode': 'fast_analytical'}), ({}, {'lighting_fit_views': 2})])
def test_unsupported_legacy_options_fail_before_io(tmp_path, geometry, appearance):
    out = tmp_path / 'out'
    with pytest.raises(ValueError):
        reconstruct(None, out, geometry=geometry, appearance=appearance)
    assert not out.exists()
