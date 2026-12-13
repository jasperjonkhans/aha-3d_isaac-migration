"""Bounded AHA-3D reconstruction from calibrated observations to editable Isaac USD."""
import json
import re
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path

from aha3d.engine.decision import NO_TOOLS, UNUSED_FEATURES, DecisionError, Thread, ask_payload
from aha3d.io import write
from aha3d.oss_config import (
    DEFAULT_APPEARANCE_MODEL,
    DEFAULT_GEOMETRY_MODEL,
    REASONING_EFFORTS,
)

from .evidence import comparison_evidence, prepare_views, reference_measurements


def _object(required=(), **properties):
    return dict(type='object', properties=properties, required=list(required), additionalProperties=False)


def _array(items, minimum, maximum):
    return dict(type='array', items=items, minItems=minimum, maxItems=maximum)


_NUMBER = dict(type='number')
_UNIT = dict(type='number', minimum=0, maximum=1)
_POSITIVE = dict(type='number', minimum=1e-8)
_ID = dict(type='string', minLength=1)
_VEC3 = _array(_NUMBER, 3, 3)
_LOCAL_VERTEX = _array(dict(type='number', minimum=-0.5, maximum=0.5), 3, 3)
_LOOK = dict(color=_array(_UNIT, 3, 3), roughness=_UNIT, metallic=_UNIT)
_LIGHTS = _array(_object(('id', 'type', 'intensity'), id=_ID,
                         type=dict(enum=['dome', 'sphere', 'rect']), intensity=dict(type='number', minimum=0),
                         color=_LOOK['color'], center=_VEC3, rotation=_VEC3,
                         radius=_POSITIVE, width=_POSITIVE, height=_POSITIVE), 1, 24)
_SCENE = _object(('objects', 'lights'), objects=_array(_object(
    ('id', 'shape', 'center', 'size'), id=_ID, shape=dict(enum=['box', 'sphere', 'cylinder', 'mesh']),
    center=_VEC3, size=_array(_POSITIVE, 3, 3), rotation=_VEC3, **_LOOK,
    vertices=_array(_LOCAL_VERTEX, 3, 1024), faces=_array(_array(dict(type='integer', minimum=0), 3, 64), 1, 1024),
), 1, 120), lights=_LIGHTS)
_APPEARANCE = _object(('materials', 'lights'),
                      materials=_array(_object(('id', *_LOOK), id=_ID, **_LOOK), 1, 120), lights=_LIGHTS)

_GEOMETRY_GUIDE = """Reconstruct the static interior in predicted metres, world Z up, from these exact
OpenCV cameras (c2w maps right/down/forward into world; K maps to the stated raster). Infer the floor,
ceiling and visible walls from multi-view junctions, parallax and Pi3X measurements when supplied.
Author wall segments around actual openings; don't seal a doorway or place front walls in the camera path.
Build the furniture and fixtures at their supported size, orientation and position. Avoid people, camera
rigs, baked shadows and duplicate objects seen in different photos. For compound furniture use named
parts; mesh vertices are normalized local offsets multiplied by full size, default primitive range [-.5,.5]
and cylinder axis local Z. Rotation is XYZ degrees. IDs are ASCII USD identifiers; retain them between
revisions for the same parts. Colors are linear RGB. Start geometry with a neutral dome near intensity 1000;
adjust if the render warrants it. No assets, paths, code or commands. Model materials and lighting only
roughly until the appearance pass."""
_COMPARISON_GUIDE = """Each comparison is labeled by exact revision and slot. Panels are source photo,
Isaac render and 2x absolute pixel RGB difference on the same raster/calibration; RGB MAE is normalized to
0..1 and is not a ranking. Assess silhouettes, alignment and visible support across views separately from
colors/shadows and transient source content. Only select a supplied rendered revision."""


class _DecisionThread(Thread):
    def config(self):
        return [*super().config(), '-c', 'web_search="disabled"', '-c', 'mcp_servers={}']


def _thread(directory, settings, default_model):
    return _DecisionThread(directory, model=settings.get('model') or default_model,
                           effort=settings.get('reasoning_effort') or 'high', transport='app-server',
                           disable=(*UNUSED_FEATURES, 'shell_tool'), max_answer_chars=260_000)


def _evaluate(request, directory, *, isaac_python, gpu):
    from .runner import evaluate

    return evaluate(request, directory, isaac_python=isaac_python, gpu=gpu)


def _ids(records):
    ids = set()
    for record in records:
        identifier = record['id']
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', identifier) or identifier in ids:
            raise ValueError(f'Unsafe or duplicate Isaac identifier: {identifier!r}')
        ids.add(identifier)
    return ids


def _validate_lights(lights):
    _ids(lights)
    for light in lights:
        kind = light['type']
        allowed = {'dome': set(), 'sphere': {'radius'}, 'rect': {'width', 'height'}}[kind]
        if ({'radius', 'width', 'height'} - allowed).intersection(light):
            raise ValueError(f'{kind} light {light["id"]} has unsupported dimensions')
        if kind != 'dome' and 'center' not in light:
            raise ValueError(f'{kind} light {light["id"]} requires a center')


def _validate_scene(scene):
    _ids(scene['objects'])
    _validate_lights(scene['lights'])
    for obj in scene['objects']:
        if obj['shape'] == 'mesh':
            if ('vertices' not in obj or 'faces' not in obj or
                    any(len(set(face)) != len(face) or max(face) >= len(obj['vertices']) for face in obj['faces'])):
                raise ValueError(f'Mesh {obj["id"]} requires faces with distinct, valid vertex indices')
        elif 'vertices' in obj or 'faces' in obj:
            raise ValueError(f'Primitive {obj["id"]} cannot contain mesh data')


def _attach_candidates(*candidates):
    """Supply every competing revision's measured comparison in the stated image order."""
    summary, images = [], []
    for candidate in candidates:
        summary.append(dict(revision=candidate['revision'], views=[dict(slot=view['slot'], rgb_mae=view['rgb_mae'])
                                                                  for view in candidate['views']]))
        images.extend(view['comparison'] for view in candidate['views'])
    return json.dumps(summary, separators=(',', ':')), images


def _settings(geometry, appearance):
    for label, settings, keys in (
        ('geometry', geometry, {'coverage_mode', 'object_coverage', 'max_refinement_rounds', 'task_instructions'}),
        ('appearance', appearance, {'mode'}),
    ):
        unsupported = set(settings) - keys - {'enabled', 'model', 'reasoning_effort'}
        if unsupported:
            raise ValueError(f'Unsupported Isaac {label} settings: {", ".join(sorted(unsupported))}')
        model, effort = settings.get('model'), settings.get('reasoning_effort')
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError(f'{label}.model must be a nonempty model ID')
        if effort is not None and effort not in REASONING_EFFORTS:
            raise ValueError(f'{label}.reasoning_effort must be one of {REASONING_EFFORTS}')
    rounds = geometry.get('max_refinement_rounds', 1)
    if type(rounds) is not int or rounds < 0:
        raise ValueError('geometry.max_refinement_rounds must be a nonnegative integer')
    if geometry.get('coverage_mode', 'agent') != 'agent' or geometry.get('enabled', True) is not True:
        raise ValueError('Isaac geometry always runs with coverage_mode=agent')
    if geometry.get('object_coverage', 'all') not in ('main', 'all'):
        raise ValueError('geometry.object_coverage must be main or all')
    if geometry.get('task_instructions') is not None and not isinstance(geometry['task_instructions'], str):
        raise ValueError('geometry.task_instructions must be text')
    if type(appearance.get('enabled', True)) is not bool or appearance.get('mode', 'full') != 'full':
        raise ValueError('Isaac appearance requires mode=full and a boolean enabled setting')
    return rounds


def reconstruct(inputs, out, *, isaac_python, gpu, geometry, appearance, reference=None,
                evaluate_revision: Callable[[dict, Path], dict] | None = None,
                check_render_budget: Callable[[], None] | None = None):
    """Evaluate new immutable revisions; publish a result only after model review."""
    rounds = _settings(geometry, appearance)
    if type(gpu) is not int or gpu < 0:
        raise ValueError('gpu must be a nonnegative integer')
    if evaluate_revision is None:
        evaluate_revision = partial(_evaluate, isaac_python=isaac_python, gpu=gpu)
    run = Path(out).resolve() / 'isaac'
    run.mkdir(parents=True, exist_ok=False)
    views, sources = prepare_views(inputs, run / 'source')
    measurements = reference_measurements(reference, views, inputs) if reference is not None else None
    observation = dict(cameras=views, source_frames=[row['source_frame'] for row in sources], pi3x=measurements)
    write(run / 'observations.json', observation)
    source_images = [row['photo'] for row in sources]
    coverage = ('Include all identifiable static objects and fixtures supported by the evidence.'
                if geometry.get('object_coverage', 'all') == 'all' else 'Focus on major furniture and fixtures.')
    observations = ('Source images follow camera order. Pi3X, if present, contains same-source samples in 6x4 '
                    'image cells starting at upper left, with estimated world XYZ and camera-forward depth in metres. '
                    'Missing cells are not proof of empty space. Treat measurements as noisy.\n' +
                    json.dumps(observation, separators=(',', ':')))
    history, proposals = [], {}

    def evaluate(scene, stage):
        revision = f'r{len(history)+1:03d}'
        directory = run / revision
        directory.mkdir()
        write(directory / 'proposal.json', scene)
        receipt = evaluate_revision(dict(revision=revision, scene=scene, views=views), directory)
        candidate = dict(stage=stage, **comparison_evidence(receipt, revision, directory, views, sources))
        write(directory / 'evidence.json', candidate)
        history.append(candidate)
        proposals[revision] = scene
        return candidate

    with closing(_thread(run / 'geometry_decisions', geometry, DEFAULT_GEOMETRY_MODEL)) as agent:
        task = geometry.get('task_instructions') or '(none)'
        scene = ask_payload(agent, 'geometry_proposal',
                            f'{NO_TOOLS}\n{_GEOMETRY_GUIDE}\n{coverage}\nOperator instructions: {task}\n{observations}',
                            _SCENE, images=source_images, validate=_validate_scene)
        best = None
        for attempt in range(rounds + 1):
            current = evaluate(scene, 'geometry')
            candidates = {c['revision']: c for c in (best, current) if c is not None}
            context, images = _attach_candidates(*candidates.values())
            refine = attempt < rounds
            schema = _object(('selected_revision', 'reason', 'next_scene'),
                             selected_revision=dict(enum=list(candidates)), reason=dict(type='string', minLength=1),
                             next_scene=dict(anyOf=[{'type': 'null'}, _SCENE]) if refine else dict(type='null'))

            def validate(review):
                if review['next_scene'] is not None:
                    _validate_scene(review['next_scene'])

            instruction = ('If a concrete geometry improvement is justified, give a complete next_scene based on '
                           'the selected revision; otherwise use null. Keep the same IDs for unchanged parts.' if refine else
                           'The refinement budget is exhausted: next_scene must be null.')
            review = ask_payload(agent, f'geometry_review_{current["revision"]}',
                                 f'{NO_TOOLS}\n{_COMPARISON_GUIDE}\n{_GEOMETRY_GUIDE}\n{coverage}\n'
                                 f'Select the best rendered geometry and explain why. {instruction}\n'
                                 f'Image order and errors: {context}', schema, images=images, validate=validate)
            best = candidates[review['selected_revision']]
            scene = review['next_scene']
            if scene is None:
                break

    geometry_revision = best['revision']
    if appearance.get('enabled', True):
        with closing(_thread(run / 'appearance_decisions', appearance, DEFAULT_APPEARANCE_MODEL)) as agent:
            base_scene = proposals[geometry_revision]
            ids = _ids(base_scene['objects'])

            def validate(looks):
                if _ids(looks['materials']) != ids:
                    raise ValueError('Appearance requires exactly one material record per existing object ID')
                _validate_lights(looks['lights'])

            context, images = _attach_candidates(best)
            layout = [dict((key, value) for key, value in obj.items() if key not in ('vertices', 'faces'))
                      for obj in base_scene['objects']]

            def before_dispatch():
                try:
                    check_render_budget()
                except TimeoutError as error:
                    raise DecisionError(str(error)) from error

            if check_render_budget is not None:
                check_render_budget()
            look = ask_payload(agent, 'appearance_proposal',
                               f'{NO_TOOLS}\n{_COMPARISON_GUIDE}\nMatch photographed materials and lighting without '
                               'changing geometry. Provide linear base RGB, roughness and metallic for each object ID, '
                               'and a complete light rig (dome fill, sphere for local sources, rect emitting local -Z; '
                               'world Z up, metres and XYZ degrees). Separate shadows and exposure from surface color; '
                               'use highlights and emissive fixtures in the photos to infer lighting direction.\n'
                               f'Image order: {context}\nCameras (OpenCV c2w): {json.dumps(views)}\n'
                               f'Objects: {json.dumps(layout)}\nCurrent lights: {json.dumps(base_scene["lights"])}',
                               _APPEARANCE, images=images, validate=validate,
                               before_dispatch=before_dispatch if check_render_budget is not None else None)
            materials = {row['id']: row for row in look['materials']}
            scene = dict(objects=[obj | materials[obj['id']] for obj in base_scene['objects']], lights=look['lights'])
            current = evaluate(scene, 'appearance')
            candidates = {c['revision']: c for c in (best, current)}
            context, images = _attach_candidates(*candidates.values())
            schema = _object(('selected_revision', 'reason'), selected_revision=dict(enum=list(candidates)),
                             reason=dict(type='string', minLength=1))
            review = ask_payload(agent, 'appearance_review',
                                 f'{NO_TOOLS}\n{_COMPARISON_GUIDE}\nSelect the revision whose materials and lighting '
                                 f'best match the source across views. Keep the baseline if the edit is worse.\n{context}',
                                 schema, images=images)
            best = candidates[review['selected_revision']]

    result = dict(status='ok', revision=best['revision'], scene=best['scene'], evidence=best['views'],
                  geometry_revision=geometry_revision, observations=str(run / 'observations.json'), revisions=history)
    write(run / 'result.json', result)
    return result
