"""Native Isaac reconstruction, optional Modal rendering, and Pi3X input preparation.

``run`` passes validated positional Inputs and a choice of renderer to the
controller. The controller owns revisions and returns the selected USD and its
evidence; the CLI prints that result as JSON and treats only status ``ok`` as
success. Pi3X source-frame extraction is the only CLI-owned artifact of ``run``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import oss_config as cfg
from . import runtime as rt_helpers
from .io import read

IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'})
_DEFAULT_MODAL_MINUTES = 10


def _default_root() -> Path:
    env = os.environ.get('AHA3D_ROOT') or os.environ.get('INDOOR_PROJECT_ROOT')
    if env:
        return Path(env).resolve()
    source = Path(__file__).resolve().parents[1]
    if source.name == 'src' and (source.parent / 'pyproject.toml').is_file():
        return source.parent
    return Path.cwd()


def _prompt(label: str, default: str | None = None) -> str:
    suffix = f' [{default}]' if default else ''
    answer = input(f'{label}{suffix}: ').strip()
    return answer if answer else (default or '')


def _cmd_init(args, root: Path) -> int:
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    run_path = root / args.scaffold_run if args.scaffold_run else None
    if run_path is not None:
        if out_path.resolve() == run_path.resolve():
            raise ValueError('Choose distinct paths for the runtime profile and starter run config')
        if run_path.exists() and not args.force:
            raise ValueError(f'{run_path} already exists (pass --force to overwrite)')
    if out_path.exists() and not args.force:
        if args.non_interactive:
            print(f'aha3d init: {out_path} already exists (pass --force to overwrite)', file=sys.stderr)
            return 1
        confirm = _prompt(f'{out_path} already exists. Overwrite? (y/N)', 'N')
        if confirm.lower() not in ('y', 'yes'):
            print('Aborted.')
            return 1

    detected = cfg.detect_runtime()
    isaac_python = args.isaac_python or detected['isaac_python']
    gpu = args.gpu if args.gpu is not None else detected['gpu']
    pi3x = {key: getattr(args, f'pi3x_{key}') or detected['pi3x'][key]
            for key in ('python', 'repo', 'checkpoint')}
    python_bin = args.python

    if not args.non_interactive:
        print('AHA-3D runtime setup')
        isaac_python = _prompt('Isaac Sim 6.2 python.sh or environment Python', isaac_python)
        gpu = int(_prompt('NVIDIA GPU index', str(gpu)))
        if _prompt('Configure optional Pi3X prep? (y/N)', 'y' if any(pi3x.values()) else 'N').lower() in ('y', 'yes'):
            python_bin = _prompt('Host Python for prep if Pi3X Python is unset', python_bin or detected['python'])
            pi3x = {
                'python': _prompt('Pi3X Python (blank to use host Python)', pi3x['python']),
                'repo': _prompt('Pi3X repo directory', pi3x['repo']),
                'checkpoint': _prompt('Pi3X checkpoint path', pi3x['checkpoint']),
            }
        else:
            pi3x = {}

    if not isaac_python.strip():
        raise ValueError('Provide an Isaac Sim executable path or set ISAAC_PYTHON')
    if gpu < 0:
        raise ValueError('--gpu must be a nonnegative GPU index')
    profile = {'schema_version': cfg.SCHEMA_VERSION, 'isaac_python': isaac_python, 'gpu': gpu}
    if python_bin:
        profile['python'] = python_bin
    prep_paths = {key: value for key, value in pi3x.items() if value}
    if prep_paths:
        profile['pi3x'] = prep_paths

    cfg.save_json(out_path, profile)
    print(f'Wrote runtime profile: {out_path}')
    if isaac_python == '${ISAAC_PYTHON}':
        print('Set ISAAC_PYTHON or edit runtime.isaac_python before running reconstruction.')

    if run_path is not None:
        try:
            runtime_ref = str(out_path.resolve().relative_to(root))
        except ValueError:
            runtime_ref = str(out_path.resolve())
        run_name = run_path.parent.name if run_path.stem == 'run' else run_path.stem.removesuffix('.run')
        cfg.save_json(run_path, cfg.scaffold_run_config(runtime_ref, name=run_name))
        print(f'Wrote starter run config: {run_path}')

    return 0


def _print_table(rows: list[tuple[str, str]]) -> None:
    width = max((len(k) for k, _ in rows), default=12)
    for key, value in rows:
        print(f'  {key:<{width}} : {value}')


def _output_dir(run, override=None) -> Path:
    """Keep extraction and Isaac artifacts fresh, including through directory aliases."""
    out = Path(override or run['out']).resolve()
    inputs = run['input']
    if out.exists() and not out.is_dir():
        raise ValueError(f'Output is not a directory: {out}')
    if inputs.get('pi3x'):
        if out.is_relative_to(Path(inputs['pi3x']).resolve()):
            raise ValueError('Choose an output directory outside the prepared Pi3X bundle')
        reserved = ('source_frames', 'isaac')
    else:
        frames = Path(inputs['frames'])
        if (frames.is_dir() and out.is_relative_to(frames)) or (frames.is_file() and out == frames.parent):
            raise ValueError('Choose an output directory separate from the source frames')
        reserved = ('isaac',)
    for name in reserved:
        path = out / name
        if path.is_symlink() or path.exists():
            raise ValueError(f'Refusing to reuse {path}. Choose a fresh output directory.')
    return out


def _check_modal_runtime_override(args) -> None:
    if args.runtime is not None:
        raise ValueError('--runtime cannot be used with --modal; Modal does not use a local runtime profile')


def _cmd_check_config(args, root: Path) -> int:
    if args.modal:
        _check_modal_runtime_override(args)
        if not args.config:
            raise ValueError('check-config --modal requires --config <run.json>')
    if not args.config and not args.runtime:
        print('aha3d check-config: provide --config <run.json> and/or --runtime <runtime.json>', file=sys.stderr)
        return 1

    errors: list[str] = []
    rows: list[tuple[str, str]] = []
    runtime_spec = args.runtime

    if args.config:
        run_path = args.config.resolve()
        rows.append(('Run config', str(run_path)))
        try:
            run_cfg, run_errors = cfg.validate_run_config(read(run_path), root, check_exists=True)
        except (OSError, ValueError) as exc:
            errors.append(f'Failed to read run config: {exc}')
        else:
            errors.extend(run_errors)
            if not run_errors:
                try:
                    _output_dir(run_cfg)
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
            if not args.modal and runtime_spec is None:
                runtime_spec = run_cfg.get('runtime')
            if run_cfg:
                geom, app = run_cfg['geometry'], run_cfg['appearance']
                rows += [
                    ('Scene name', str(run_cfg['name'])),
                    ('Output dir', str(run_cfg['out'])),
                    ('Geometry', (f'mode={geom["coverage_mode"]} objects={geom["object_coverage"]} '
                                  f'rounds={geom["max_refinement_rounds"]} model={geom["model"]}')),
                    ('Appearance', f'enabled={app["enabled"]} mode={app["mode"]} model={app["model"]}'),
                ]

    if args.modal:
        from .isaac.modal_runner import GPU

        rows += [('Backend', 'Modal'), ('GPU', f'{GPU} (Sandbox index 0)')]
    else:
        rt_path = cfg.resolve_runtime_path(root, runtime_spec)
        rows.append(('Runtime config', str(rt_path)))
        try:
            runtime_cfg = cfg.load_runtime(runtime_spec, root, check_exists=True)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        else:
            rows += [('Isaac Python', runtime_cfg['isaac_python']), ('GPU', str(runtime_cfg['gpu']))]

    print('AHA-3D Configuration Check (Isaac Sim)')
    _print_table(rows)
    if errors:
        print('\nErrors:')
        for item in errors:
            print(f'  [ERR]  {item}')
        return 1
    print('\nStatus: OK')
    return 0


def _cmd_prep(args, root: Path) -> int:
    overrides = {'repo': args.upstream, 'checkpoint': args.checkpoint}
    runtime_cfg = cfg.load_runtime(args.runtime, root, check_exists=not args.dry_run, for_prep=True,
                                   pi3x_overrides={k: str(v) for k, v in overrides.items() if v is not None})
    pi3x = runtime_cfg['pi3x']
    python_bin = pi3x.get('python') or runtime_cfg['python']

    if not pi3x.get('repo'):
        raise ValueError('Pi3X upstream repo is required (set runtime.pi3x.repo or pass --upstream)')
    if not pi3x.get('checkpoint'):
        raise ValueError('Pi3X checkpoint is required (set runtime.pi3x.checkpoint or pass --checkpoint)')

    if args.out.is_symlink() or args.out.exists():
        raise ValueError(f'Choose a new directory for the Pi3X bundle: {args.out}')
    script = Path(__file__).resolve().parent / 'pi3x/reconstruct.py'
    cmd = [python_bin, str(script)]
    if args.image:
        cmd += ['--image', str(Path(args.image).resolve())]
    else:
        source = Path(args.video).resolve()
        flag = '--image' if source.suffix.lower() in IMAGE_SUFFIXES else '--video'
        cmd += [flag, str(source)]
    cmd += [
        '--upstream', pi3x['repo'],
        '--checkpoint', pi3x['checkpoint'],
        '--output', str(Path(args.out).resolve()),
        '--num-frames', str(args.num_frames),
        '--pixel-limit', str(args.pixel_limit),
        '--confidence', str(args.confidence),
    ]
    if args.frame_indices:
        cmd += ['--frame-indices', str(Path(args.frame_indices).resolve())]

    gpu = runtime_cfg['gpu']
    if args.dry_run:
        print(json.dumps({'command': cmd, 'gpu': gpu}, indent=2))
        return 0
    if not rt_helpers.visible_gpus([gpu]):
        raise ValueError(f'Pi3X GPU {gpu} is hidden by CUDA_VISIBLE_DEVICES')
    env = dict(os.environ, **rt_helpers.gpu_env(gpu))
    subprocess.run(cmd, cwd=root, env=env, check=True)
    return 0


def _load_inputs(paths: dict, out: Path):
    """Normalize source observations with the established frame/camera slot ordering."""
    from .video_input.fixed_inputs import Inputs

    if paths.get('frames'):
        manifest = Path(paths['frames'])
        if manifest.is_dir():
            manifest /= 'manifest.json'
    else:
        from .video_input import frames
        manifest = out / 'source_frames/manifest.json'
        frames.extract(Path(paths['pi3x']) / 'inputs.json', manifest.parent)
    return Inputs(manifest, paths['cameras'])


def _modal_plan(out: Path, minutes: int, *, mode: str, artifacts: list[str]) -> dict:
    from .isaac.modal_runner import GPU, ISAAC_IMAGE

    return {
        'status': 'preview', 'backend': 'modal', 'mode': mode, 'out': str(out),
        'image': ISAAC_IMAGE, 'gpu_type': GPU, 'gpu': 0, 'minutes': minutes,
        'sandbox_timeout_seconds': minutes * 60, 'artifacts': artifacts,
    }


def _cmd_modal_smoke(args, _root: Path) -> int:
    out = args.out.resolve()
    if args.out.is_symlink() or out.exists():
        raise ValueError(f'Choose a new directory for the Modal smoke: {args.out}')
    minutes = args.minutes or _DEFAULT_MODAL_MINUTES
    if not args.live:
        print(json.dumps(_modal_plan(out, minutes, mode='smoke', artifacts=[
            'scene.usda', 'scene_edited.usda', 'view_7.png', 'view_2.png',
        ]), indent=2))
        return 0

    from .isaac.modal_runner import ModalRenderer

    with ModalRenderer(minutes=minutes) as renderer:
        out.mkdir(parents=True, exist_ok=False)
        result = renderer.smoke(out)
    print(json.dumps(result, indent=2))
    return 0 if result.get('status') == 'ok' else 1


def _cmd_run(args, root: Path) -> int:
    if args.modal:
        _check_modal_runtime_override(args)
        if args.gpus is not None:
            raise ValueError('--gpus cannot be used with --modal; the Sandbox GPU index is fixed to 0')
    elif args.live or args.minutes is not None:
        raise ValueError('--live and --minutes require --modal for reconstruction')

    preview = args.dry_run or (args.modal and not args.live)
    run = cfg.load_run_config(args.config, root, check_exists=not preview)
    if args.modal:
        isaac_python, gpu = None, 0
    else:
        runtime_spec = args.runtime if args.runtime is not None else run['runtime']
        runtime = cfg.load_runtime(runtime_spec, root, check_exists=not preview)
        isaac_python = runtime['isaac_python']
        gpu = args.gpus if args.gpus is not None else runtime['gpu']

    out = _output_dir(run, args.out)
    if gpu < 0:
        raise ValueError('--gpus must be a nonnegative GPU index')
    geometry, appearance = run['geometry'], run['appearance']
    if args.model is not None:
        model = args.model.strip()
        if not model:
            raise ValueError('--model must be a nonempty model ID')
        geometry['model'] = appearance['model'] = model
    if args.rounds is not None:
        if args.rounds < 0:
            raise ValueError('--rounds must be a nonnegative integer')
        geometry['max_refinement_rounds'] = args.rounds
    if args.object_coverage is not None:
        geometry['object_coverage'] = args.object_coverage
    if args.stage is not None:
        appearance['enabled'] = args.stage == 'all'

    minutes = args.minutes or _DEFAULT_MODAL_MINUTES
    if preview:
        if args.modal:
            plan = _modal_plan(out, minutes, mode='reconstruction', artifacts=[
                'isaac/result.json', 'isaac/r*/scene.usda', 'isaac/r*/view_*.png', 'isaac/r*/comparison_*.png',
            ])
        else:
            plan = {'backend': 'isaac', 'out': str(out), 'isaac_python': isaac_python, 'gpu': gpu}
        print(json.dumps(dict(plan, input=run['input'], geometry=geometry, appearance=appearance), indent=2))
        return 0

    from .isaac.controller import reconstruct

    reference = run['input'].get('reference')
    options = dict(isaac_python=isaac_python, gpu=gpu, geometry=geometry, appearance=appearance,
                   reference=Path(reference) if reference else None)
    if args.modal:
        from .isaac.modal_runner import ModalRenderer

        with ModalRenderer(minutes=minutes) as renderer:
            renderer.verify_authentication()
            inputs = _load_inputs(run['input'], out)
            result = reconstruct(inputs, out, **options, evaluate_revision=renderer.evaluate,
                                 check_render_budget=renderer.check_render_budget)
    else:
        inputs = _load_inputs(run['input'], out)
        result = reconstruct(inputs, out, **options)
    print(json.dumps(result, indent=2))
    return 0 if result.get('status') == 'ok' else 1


def _add_modal_options(parser: argparse.ArgumentParser) -> None:
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument('--dry-run', action='store_true', help='Print the plan without starting execution')
    execution.add_argument('--live', action='store_true',
                           help='Enable billable Modal execution (requires ACCEPT_EULA=Y)')
    parser.add_argument('--minutes', type=int, choices=range(1, 11), metavar='1..10',
                        help=f'Total Modal GPU Sandbox lifetime in minutes (default: {_DEFAULT_MODAL_MINUTES}, not per revision)')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='aha3d',
        description='AHA-3D: editable indoor USD scene reconstruction in Isaac Sim',
    )
    parser.add_argument(
        '--root', type=Path, default=_default_root(),
        help='Project root ($AHA3D_ROOT, else source checkout or current directory for installed wheels)',
    )
    subs = parser.add_subparsers(dest='command', required=True)

    # init
    p_init = subs.add_parser('init', help='Create a machine-local runtime profile (and optional starter run.json)')
    p_init.add_argument('--out', default=cfg.DEFAULT_RUNTIME_REL, help='Output path for runtime JSON')
    p_init.add_argument('--non-interactive', action='store_true', help='Write from flags and auto-detected defaults without prompting')
    p_init.add_argument('--isaac-python', help='Isaac Sim 6.2 python.sh or Isaac environment Python ($ISAAC_PYTHON)')
    p_init.add_argument('--python', help='Host Python for prep if Pi3X Python is unset')
    p_init.add_argument('--gpu', type=int, default=None, help='CUDA GPU index (default: auto-detected or 0)')
    p_init.add_argument('--pi3x-python', default=None, help='Optional Pi3X Python executable')
    p_init.add_argument('--pi3x-repo', default=None, help='Optional Pi3X repository directory')
    p_init.add_argument('--pi3x-checkpoint', default=None, help='Pi3X checkpoint path (required for prep unless supplied with --checkpoint)')
    p_init.add_argument('--scaffold-run', default=None, help='Also write a starter run config JSON to this path')
    p_init.add_argument('--force', action='store_true', help='Overwrite existing config files')

    # check-config
    p_check = subs.add_parser('check-config', help='Validate native reconstruction config and input paths')
    p_check.add_argument('--config', type=Path, default=None, help='Path to run.json')
    p_check.add_argument('--runtime', default=None, help='Override local runtime profile path or name')
    p_check.add_argument('--modal', action='store_true', help='Check a run config without a local Isaac profile')

    # prep
    p_prep = subs.add_parser('prep', help='Prepare Pi3X reference geometry and cameras from a video or photograph')
    src = p_prep.add_mutually_exclusive_group(required=True)
    src.add_argument('--video', type=Path, help='Input video file (or single image)')
    src.add_argument('--image', type=Path, help='Single input photograph')
    p_prep.add_argument('--out', type=Path, required=True, help='New output directory for Pi3X bundle')
    p_prep.add_argument('--runtime', default=None, help='Runtime profile path or name')
    p_prep.add_argument('--upstream', type=Path, default=None, help='Override runtime.pi3x.repo')
    p_prep.add_argument('--checkpoint', type=Path, default=None, help='Override runtime.pi3x.checkpoint')
    p_prep.add_argument('--num-frames', type=int, choices=(32, 64), default=32, help='Frame count tier for video')
    p_prep.add_argument('--frame-indices', type=Path, default=None, help='Optional JSON list of native frame indices')
    p_prep.add_argument('--pixel-limit', type=int, default=255000, help='Pi3X processed pixel budget')
    p_prep.add_argument('--confidence', type=float, default=0.5, help='Pi3X point confidence threshold')
    p_prep.add_argument('--dry-run', action='store_true', help='Print resolved Pi3X command without running')

    # run
    p_run = subs.add_parser('run', help='Reconstruct an editable USD scene in Isaac Sim from a run.json config')
    p_run.add_argument('--config', type=Path, required=True, help='Path to run.json')
    p_run.add_argument('--out', type=Path, default=None, help='Override output directory from run.json')
    p_run.add_argument('--runtime', default=None, help='Override local runtime profile path or name')
    p_run.add_argument('--gpus', type=int, help='Local NVIDIA GPU index (default: runtime.gpu)')
    p_run.add_argument('--modal', action='store_true', help='Use Modal rendering (offline preview unless --live is set)')
    p_run.add_argument('--stage', choices=('geometry', 'all'), help='Run geometry alone or with appearance')
    p_run.add_argument('--model', help='Override model ID for geometry and appearance')
    p_run.add_argument('--appearance-mode', choices=('full',), help='Native appearance supports full mode')
    p_run.add_argument('--rounds', type=int, help='Override geometry.max_refinement_rounds')
    p_run.add_argument('--coverage-mode', choices=(cfg.DEFAULT_COVERAGE_MODE,), help='Native geometry supports agent mode')
    p_run.add_argument(
        '--object-coverage', choices=cfg.OBJECT_COVERAGE_LEVELS,
        help='Override geometry.object_coverage (all visible objects [default] or main furniture)',
    )
    _add_modal_options(p_run)

    p_smoke = subs.add_parser('modal-smoke', help='Preview or run the synthetic Isaac GPU smoke on Modal')
    p_smoke.add_argument('--out', type=Path, required=True, help='New output directory for smoke artifacts')
    _add_modal_options(p_smoke)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    handlers = {
        'init': _cmd_init,
        'check-config': _cmd_check_config,
        'prep': _cmd_prep,
        'run': _cmd_run,
        'modal-smoke': _cmd_modal_smoke,
    }
    try:
        return handlers[args.command](args, root)
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(f'aha3d: {exc}', file=sys.stderr)
        return 1
