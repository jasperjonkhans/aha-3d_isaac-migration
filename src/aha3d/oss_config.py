"""Public JSON configuration for native Isaac reconstruction and optional Pi3X prep."""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import runtime as runtime_helpers
from .io import file_matches, read, write

SCHEMA_VERSION = 1
DEFAULT_RUNTIME_REL = 'configs/runtime.local.json'
DEFAULT_GEOMETRY_MODEL = 'gpt-6.2-astra'
DEFAULT_APPEARANCE_MODEL = 'gpt-6.2-sol'
DEFAULT_COVERAGE_MODE = 'agent'
DEFAULT_REFINEMENT_ROUNDS = 1
DEFAULT_OBJECT_COVERAGE = 'all'
REASONING_EFFORTS = ('low', 'medium', 'high', 'xhigh')
OBJECT_COVERAGE_LEVELS = ('all', 'main')

_ENV_PATTERN = re.compile(r'\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)')
_RUNTIME_KEYS = {'schema_version', 'isaac_python', 'gpu', 'python', 'pi3x'}
_RUN_KEYS = {'schema_version', 'name', 'out', 'runtime', 'input', 'geometry', 'appearance'}
_INPUT_KEYS = ('video', 'frames', 'cameras', 'pi3x', 'reference')


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expand_str(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(value))


def resolve_path(root: Path, value: str, *, follow_symlinks: bool = True, is_executable: bool = False) -> tuple[str, list[str]]:
    """Expand env/tilde and resolve against ``root`` (or PATH for bare executables)."""
    expanded = expand_str(value.strip())
    unresolved = _ENV_PATTERN.findall(expanded)
    if unresolved:
        return expanded, unresolved
    if is_executable and os.sep not in expanded:
        return shutil.which(expanded) or expanded, []
    candidate = root.resolve() / expanded
    return (str(candidate.resolve()) if follow_symlinks else os.path.abspath(candidate)), []


def _check_unknown_keys(mapping: dict, allowed, context: str, errors: list[str]) -> None:
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        errors.append(f'{context}: unsupported field(s): {", ".join(unknown)}')


def _check_version(mapping: dict, context: str, errors: list[str]) -> None:
    if type(mapping.get('schema_version')) is not int or mapping['schema_version'] != SCHEMA_VERSION:
        errors.append(f'{context}.schema_version must be {SCHEMA_VERSION}')


def _resolve_field(root, value, label, errors, *, check_exists=False, kind='file'):
    if not _is_nonempty_str(value):
        errors.append(f'{label}: required nonempty path')
        return None
    # Keep venv Python symlinks, and keep output paths distinct from resolved inputs.
    resolved, unresolved = resolve_path(root, value, follow_symlinks=kind not in ('executable', 'output'),
                                        is_executable=kind == 'executable')
    path = Path(resolved)
    if unresolved:
        errors.append(f'{label}: unresolved environment variable(s): {", ".join(unresolved)}')
    elif check_exists:
        if kind == 'manifest' and path.is_dir():
            path /= 'manifest.json'
        if kind == 'dir' and not path.is_dir():
            errors.append(f'{label}: directory not found at {path}')
        elif kind != 'dir' and not path.is_file():
            errors.append(f'{label}: {"executable" if kind == "executable" else "file"} not found at {path}')
        elif kind == 'executable' and not os.access(path, os.X_OK):
            errors.append(f'{label}: file is not executable: {path}')
    return resolved


def detect_runtime() -> dict:
    """Prepare init defaults without loading either reconstruction runtime."""
    available = []
    if shutil.which('nvidia-smi'):
        try:
            proc = subprocess.run(
                ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if proc.returncode == 0:
                available = runtime_helpers.visible_gpus([int(line) for line in proc.stdout.split() if line.isdigit()])
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        'isaac_python': os.environ.get('ISAAC_PYTHON') or '${ISAAC_PYTHON}',
        'gpu': available[0] if available else 0,
        'python': sys.executable,
        'pi3x': {key: os.environ.get(env) for key, env in (
            ('python', 'PI3X_PYTHON'), ('repo', 'PI3X_REPO'), ('checkpoint', 'PI3X_CHECKPOINT'),
        )},
    }


def resolve_runtime_path(root: Path, spec: str | Path | None = None) -> Path:
    """Resolve a runtime path or profile name relative to ``root``."""
    root = Path(root).resolve()
    if spec is None:
        local = root / DEFAULT_RUNTIME_REL
        if local.is_file():
            return local
        fallback = root / 'configs/runtime.json'
        return fallback if fallback.is_file() else local
    expanded = expand_str(str(spec).strip())
    if '/' in expanded or '\\' in expanded or expanded.endswith('.json'):
        return root / expanded
    for candidate in (
        root / 'configs' / f'{expanded}.local.json',
        root / 'configs' / f'{expanded}.json',
        root / 'configs' / f'runtime.{expanded}.json',
    ):
        if candidate.is_file():
            return candidate
    return root / 'configs' / f'{expanded}.local.json'


def validate_runtime(runtime: dict, root: Path, *, check_exists: bool = True, for_prep: bool = False,
                     pi3x_overrides: dict | None = None) -> tuple[dict, list[str]]:
    """Resolve the executables and paths used by the requested command."""
    errors: list[str] = []
    if not isinstance(runtime, dict):
        return {}, ['runtime must be a JSON object']
    _check_unknown_keys(runtime, _RUNTIME_KEYS, 'runtime', errors)
    _check_version(runtime, 'runtime', errors)

    gpu = runtime.get('gpu', 0)
    if type(gpu) is not int or gpu < 0:
        errors.append('runtime.gpu: must be a nonnegative integer (one GPU)')
    resolved = {'gpu': gpu}
    if not for_prep:
        resolved['isaac_python'] = _resolve_field(
            root, runtime.get('isaac_python', '${ISAAC_PYTHON}'), 'runtime.isaac_python', errors,
            check_exists=check_exists, kind='executable',
        )

    pi3x = runtime.get('pi3x')
    if pi3x is not None:
        if isinstance(pi3x, dict):
            _check_unknown_keys(pi3x, ('python', 'repo', 'checkpoint'), 'runtime.pi3x', errors)
        else:
            errors.append('runtime.pi3x: must be an object or null')
    if for_prep:
        # A machine profile may have stale prep paths. Resolve only the selected inputs.
        pi3x = (pi3x if isinstance(pi3x, dict) else {}) | (pi3x_overrides or {})
        resolved['pi3x'] = {}
        if pi3x.get('python') is None:
            resolved['python'] = _resolve_field(root, runtime.get('python', sys.executable), 'runtime.python', errors,
                                                check_exists=check_exists, kind='executable')
        for key, kind in (('python', 'executable'), ('repo', 'dir'), ('checkpoint', 'file')):
            if pi3x.get(key) is not None:
                resolved['pi3x'][key] = _resolve_field(root, pi3x[key], f'runtime.pi3x.{key}', errors,
                                                      check_exists=check_exists, kind=kind)
    return resolved, errors


def load_runtime(path_or_name: str | Path | None, root: Path, *, check_exists: bool = False,
                 for_prep: bool = False, pi3x_overrides: dict | None = None) -> dict:
    """Load, validate, and resolve a runtime JSON profile."""
    source = resolve_runtime_path(root, path_or_name)
    if not source.is_file():
        raise ValueError(
            f'Runtime config not found: {source}\n'
            f'Run `aha3d init` to generate {DEFAULT_RUNTIME_REL} or pass --runtime <path>.'
        )
    resolved, errors = validate_runtime(read(source), root, check_exists=check_exists, for_prep=for_prep,
                                        pi3x_overrides=pi3x_overrides)
    if errors:
        raise ValueError(f'Invalid runtime config ({source}):\n  - ' + '\n  - '.join(errors))
    return resolved


def _validate_options(run, section, defaults, errors, *, optional=()):
    label = f'run.{section}'
    raw = run.get(section, {})
    if not isinstance(raw, dict):
        errors.append(f'{label}: must be an object')
        return dict(defaults)
    _check_unknown_keys(raw, defaults.keys() | set(optional), label, errors)
    resolved = {key: raw.get(key, default) for key, default in defaults.items()}
    if resolved['model'] is None:
        resolved['model'] = defaults['model']
    elif not _is_nonempty_str(resolved['model']):
        errors.append(f'{label}.model: must be null or a nonempty string')
    else:
        resolved['model'] = resolved['model'].strip()
    if resolved['reasoning_effort'] not in REASONING_EFFORTS:
        errors.append(f'{label}.reasoning_effort: must be one of {", ".join(REASONING_EFFORTS)}')
    return resolved


def validate_run_config(run: dict, root: Path, *, check_exists: bool = False) -> tuple[dict, list[str]]:
    """Resolve native reconstruction settings without extracting frames or starting Isaac."""
    errors: list[str] = []
    if not isinstance(run, dict):
        return {}, ['run config must be a JSON object']
    _check_unknown_keys(run, _RUN_KEYS, 'run', errors)
    _check_version(run, 'run', errors)
    name = run.get('name')
    if not _is_nonempty_str(name):
        errors.append('run.name: required nonempty string')
    out = _resolve_field(root, run.get('out'), 'run.out', errors, kind='output')
    runtime_spec = run.get('runtime')
    if runtime_spec is not None and not _is_nonempty_str(runtime_spec):
        errors.append('run.runtime: must be a nonempty path or profile name')
        runtime_spec = None

    inputs = {}
    raw_input = run.get('input')
    if not isinstance(raw_input, dict):
        errors.append('run.input: required JSON object')
    else:
        _check_unknown_keys(raw_input, _INPUT_KEYS, 'run.input', errors)
        for key in _INPUT_KEYS:
            if raw_input.get(key) is not None:
                kind = {'pi3x': 'dir', 'frames': 'manifest'}.get(key, 'file')
                inputs[key] = _resolve_field(root, raw_input[key], f'run.input.{key}', errors,
                                             check_exists=check_exists, kind=kind)
        if inputs.get('pi3x') and (inputs.get('frames') or inputs.get('cameras')):
            errors.append('run.input: pi3x supplies its own frames and cameras')
        elif inputs.get('pi3x'):
            bundle = Path(inputs['pi3x'])
            inputs['cameras'] = str(bundle / 'cameras.json')
            reference = bundle / 'reference_samples.npz'
            if not inputs.get('reference') and reference.is_file():
                inputs['reference'] = str(reference)
            if check_exists:
                try:
                    _check_prepared_source(inputs)
                except (OSError, ValueError, OverflowError) as exc:
                    errors.append(f'run.input.pi3x: {exc}')
        elif inputs.get('video'):
            errors.append('run.input.video: only supported to verify a prepared pi3x source')
        elif not (inputs.get('frames') and inputs.get('cameras')):
            errors.append('run.input: provide either (frames + cameras) or a prepared pi3x bundle directory')

    geometry = _validate_options(run, 'geometry', {
        'model': DEFAULT_GEOMETRY_MODEL, 'reasoning_effort': 'high', 'coverage_mode': DEFAULT_COVERAGE_MODE,
        'object_coverage': DEFAULT_OBJECT_COVERAGE, 'max_refinement_rounds': DEFAULT_REFINEMENT_ROUNDS,
    }, errors, optional=('enabled', 'task_instructions'))
    raw_geometry = run.get('geometry')
    if isinstance(raw_geometry, dict):
        if raw_geometry.get('enabled', True) is not True:
            errors.append('run.geometry.enabled: geometry always runs; must be true')
        instructions = raw_geometry.get('task_instructions')
        if instructions is not None:
            if _is_nonempty_str(instructions):
                geometry['task_instructions'] = instructions
            else:
                errors.append('run.geometry.task_instructions: must be null or a nonempty string')
    if geometry['coverage_mode'] != DEFAULT_COVERAGE_MODE:
        errors.append('run.geometry.coverage_mode: only agent is supported for Isaac')
    if geometry['object_coverage'] not in OBJECT_COVERAGE_LEVELS:
        errors.append(f'run.geometry.object_coverage: must be one of {", ".join(OBJECT_COVERAGE_LEVELS)}')
    rounds = geometry['max_refinement_rounds']
    if type(rounds) is not int or rounds < 0:
        errors.append('run.geometry.max_refinement_rounds: must be a nonnegative integer')

    appearance = _validate_options(run, 'appearance', {
        'enabled': True, 'mode': 'full', 'model': DEFAULT_APPEARANCE_MODEL, 'reasoning_effort': 'high',
    }, errors)
    if type(appearance['enabled']) is not bool:
        errors.append('run.appearance.enabled: must be a boolean')
    if appearance['mode'] != 'full':
        errors.append('run.appearance.mode: only full is supported for Isaac')

    return {'name': name, 'out': out, 'runtime': runtime_spec, 'input': inputs,
            'geometry': geometry, 'appearance': appearance}, errors


def _valid_size(size) -> bool:
    return isinstance(size, list) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)


def _check_prepared_source(inputs: dict) -> None:
    """Check that the bundle identifies the same observations before decoding any video."""
    path = Path(inputs['pi3x']) / 'inputs.json'
    meta = read(path)
    if not isinstance(meta, dict) or not _is_nonempty_str(meta.get('source')):
        raise ValueError(f'{path} is missing the source path')
    source = Path(meta['source']).resolve()
    if not source.is_file():
        raise ValueError(f'Source media not found at {source}')
    if not file_matches(source, meta.get('source_file')):
        raise ValueError('Source file differs from the Pi3X bundle')
    if inputs.get('video') and Path(inputs['video']).resolve() != source:
        raise ValueError('Configured video differs from the prepared Pi3X source')

    indices = meta.get('frame_indices')
    if (not isinstance(indices, list) or not indices or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError('Expected ascending, unique, nonnegative frame_indices')
    times = meta.get('timestamps_seconds')
    if (not isinstance(times, list) or len(times) != len(indices)
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in times)):
        raise ValueError('Expected one finite timestamps_seconds entry per frame')
    if not _valid_size(meta.get('original_size_wh')):
        raise ValueError('Expected positive integer original_size_wh')

    cameras = read(inputs['cameras'])
    rows = cameras.get('frames') if isinstance(cameras, dict) else None
    if (not isinstance(rows, list) or len(rows) != len(indices) or
            any(not isinstance(row, dict) or type(row.get('source_frame')) is not int or row['source_frame'] != i
                for row, i in zip(rows, indices))):
        raise ValueError('Camera frame identity/order differs from Pi3X frame_indices')
    if 'processed_size_wh' in meta and any('intrinsics_source' not in row for row in rows):
        size = meta['processed_size_wh']
        if not _valid_size(size) or size != cameras.get('processed_size_wh'):
            raise ValueError('Expected matching processed_size_wh in inputs.json and cameras.json')


def load_run_config(path: str | Path, root: Path, *, check_exists: bool = False) -> dict:
    """Load a run config relative to the project root (not to its JSON file)."""
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f'Run config not found: {source}')
    resolved, errors = validate_run_config(read(source), root, check_exists=check_exists)
    if errors:
        raise ValueError(f'Invalid run config ({source}):\n  - ' + '\n  - '.join(errors))
    return resolved


def scaffold_run_config(runtime_ref: str | Path, *, name: str = 'my_room') -> dict:
    """Create a starter config using the output directory from ``aha3d prep``."""
    return {
        'schema_version': SCHEMA_VERSION, 'name': name, 'out': f'runs/{name}', 'runtime': str(runtime_ref),
        'input': {'pi3x': f'data/{name}/pi3x'},
        'geometry': {
            'model': DEFAULT_GEOMETRY_MODEL, 'reasoning_effort': 'high', 'coverage_mode': DEFAULT_COVERAGE_MODE,
            'object_coverage': DEFAULT_OBJECT_COVERAGE, 'max_refinement_rounds': DEFAULT_REFINEMENT_ROUNDS,
        },
        'appearance': {'enabled': True, 'mode': 'full', 'model': DEFAULT_APPEARANCE_MODEL, 'reasoning_effort': 'high'},
    }


def save_json(path: Path, payload: dict) -> Path:
    """Write formatted JSON atomically."""
    write(path, payload)
    return path
