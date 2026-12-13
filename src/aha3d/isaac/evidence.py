"""Calibrated source observations and revision-local comparison evidence."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageDraw

from aha3d.video_input.frames import resize_intrinsics

from .kit import render_projection
from .scene import validate_view


def prepare_views(inputs, directory):
    """Use a bounded, temporally distributed set of source cameras at one raster."""
    width, height = inputs.size
    scale = min(1.0, 960 / max(width, height))
    target = max(1, round(width * scale)), max(1, round(height * scale))
    count = len(inputs.frames)
    selected = set(np.linspace(0, count - 1, min(5, count), dtype=int).tolist())
    views, sources = [], []
    directory.mkdir()
    for slot, frame in enumerate(inputs.frames):
        view = dict(slot=slot, width=target[0], height=target[1],
                    K=resize_intrinsics(inputs.K(slot), inputs.size, target).tolist(), c2w=inputs.pose(slot).tolist())
        # Reject unusable calibrations before paying for a proposal, even on unsampled slots.
        validate_view(view, label=f'views[{slot}]')
        render_projection(view)
        if slot not in selected:
            continue
        path = directory / f'photo_{slot}.png'
        with Image.open(frame['path']) as image:
            image.convert('RGB').resize(target, Image.Resampling.LANCZOS).save(path)
        views.append(view)
        sources.append(dict(slot=slot, source_frame=frame['source_frame'], photo=str(path)))
    return views, sources


def reference_measurements(path, views, inputs):
    """Project Pi3X samples from each matching source frame into the render raster."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError('Expected an archive, got a single array')
        with archive:
            xyz, slots, ids = (archive[key] for key in ('vertices', 'frame_slot', 'frame_indices'))
            sample_transform = archive.get('world_transform')
    except (BadZipFile, EOFError, KeyError, ValueError) as exc:
        raise ValueError(f'Cannot read Pi3X reference NPZ: {exc}') from exc
    # Pi3X already writes aligned vertices. Transforms, if present, describe their basis.
    camera_transform = inputs.cameras.get('world_transform')
    for transform in (sample_transform, camera_transform):
        if transform is not None:
            matrix = np.asarray(transform)
            if matrix.shape != (4, 4) or matrix.dtype.kind not in 'fiu' or not np.isfinite(matrix).all():
                raise ValueError('Expected a finite 4x4 world transform')
    if (sample_transform is not None and camera_transform is not None and
            not np.allclose(sample_transform, camera_transform, atol=1e-4, rtol=0)):
        raise ValueError('Pi3X reference and camera world transforms differ')
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in 'fiu' or not np.isfinite(xyz).all() or
            slots.shape != (len(xyz),) or ids.ndim != 1 or
            slots.dtype.kind not in 'iu' or ids.dtype.kind not in 'iu' or
            np.any(slots < 0) or np.any(slots >= len(ids)) or np.any(ids < 0) or len(set(ids.tolist())) != len(ids)):
        raise ValueError('Invalid Pi3X reference sample arrays')
    rows = []
    sample_ids = ids[slots]
    if not np.isin(sample_ids, [frame['source_frame'] for frame in inputs.frames]).any():
        raise ValueError('Pi3X reference samples do not match any source frame')
    for view in views:
        source = inputs.frames[view['slot']]
        pose = np.asarray(view['c2w'])
        points = xyz[sample_ids == source['source_frame']]
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        forward = local[:, 2] > 0
        points, local = points[forward], local[forward]
        pixels = local @ np.asarray(view['K']).T
        uv = pixels[:, :2] / pixels[:, 2:3]
        # Raster edges are -0.5 and size-0.5 in integer pixel-center coordinates.
        cells = (uv + 0.5) / [view['width'], view['height']] * [6, 4]
        probes = []
        for y in range(4):
            for x in range(6):
                mask = ((cells[:, 0] >= x) & (cells[:, 0] < x+1) &
                        (cells[:, 1] >= y) & (cells[:, 1] < y+1))
                if mask.any():
                    probes.append(dict(cell_xy=[x, y], count=int(mask.sum()),
                                       median_world_xyz_m=np.median(points[mask], axis=0).round(3).tolist(),
                                       depth_p10_p50_p90_m=np.percentile(local[mask, 2], [10, 50, 90]).round(3).tolist()))
        rows.append(dict(slot=view['slot'], grid_wh=[6, 4], cells=probes))
    return rows


def _artifact(path, directory, suffixes):
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError('Isaac receipt artifact path must be absolute')
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(directory) or resolved.suffix.lower() not in suffixes or not resolved.is_file():
        raise ValueError(f'Isaac receipt artifact is not a file in {directory.name}: {path}')
    return resolved


def _comparison(photo, render, target, size, label):
    with Image.open(photo) as original, Image.open(render) as predicted:
        if predicted.format != 'PNG' or predicted.mode != 'RGB' or predicted.size != size:
            raise ValueError(f'{label}: Isaac render must be an RGB PNG at the requested raster {size}')
        left = np.asarray(original, dtype=np.int16)
        right = np.asarray(predicted, dtype=np.int16)
        delta = np.abs(left - right)
        # Three panels at the same calibration; captions never cover evidence pixels.
        w, h = size
        sheet = Image.new('RGB', (3 * w, h + 24), '#202020')
        draw = ImageDraw.Draw(sheet)
        for index, (patch, title) in enumerate(((original, 'PHOTO'), (predicted, 'ISAAC RENDER'),
                                                (Image.fromarray(np.minimum(delta * 2, 255).astype('uint8')), 'ABS RGB ERROR x2'))):
            sheet.paste(patch, (index * w, 24))
            draw.text((index * w + 4, 5), f'{label} | {title}', fill='white')
        sheet.save(target)
    return round(float(delta.mean() / 255), 6)


def comparison_evidence(receipt, revision, directory, views, sources):
    """Bind only complete, decoded, revision-local artifacts to a decision."""
    if not isinstance(receipt, dict) or receipt.get('revision') != revision:
        raise ValueError(f'Isaac receipt must match revision {revision}')
    scene = _artifact(receipt.get('scene'), directory, {'.usd', '.usda', '.usdc'})
    renders = receipt.get('renders')
    if not isinstance(renders, list) or any(not isinstance(row, dict) or type(row.get('slot')) is not int for row in renders):
        raise ValueError(f'{revision}: invalid Isaac render entries')
    paths = {row['slot']: _artifact(row.get('path'), directory, {'.png'}) for row in renders}
    if (set(paths) != {view['slot'] for view in views} or
            len(set(paths.values())) != len(paths) or len(paths) != len(renders)):
        raise ValueError(f'{revision}: Isaac receipt must provide one distinct render per requested slot')
    comparisons = []
    for view, source in zip(views, sources):
        slot = view['slot']
        target = directory / f'comparison_{slot}.png'
        render = paths[slot]
        if target.exists():
            raise ValueError(f'{revision}: comparison path already exists: {target.name}')
        error = _comparison(source['photo'], render, target, (view['width'], view['height']), f'{revision} view {slot}')
        comparisons.append(dict(**source, render=str(render), comparison=str(target), rgb_mae=error))
    return dict(revision=revision, scene=str(scene), views=comparisons)
