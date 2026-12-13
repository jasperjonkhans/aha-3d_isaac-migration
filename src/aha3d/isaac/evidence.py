"""Calibrated source observations and revision-local comparison evidence."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def prepare_views(inputs, directory):
    """Use a bounded, temporally distributed set of source cameras at one raster."""
    width, height = inputs.size
    scale = min(1.0, 960 / max(width, height))
    target = max(1, round(width * scale)), max(1, round(height * scale))
    sx, sy = target[0] / width, target[1] / height
    # Pillow resizes in edge coordinates; OpenCV K uses integer-indexed pixel centers.
    raster_scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    count = len(inputs.frames)
    views, sources = [], []
    directory.mkdir()
    for slot in np.linspace(0, count - 1, min(5, count), dtype=int).tolist():
        frame = inputs.frames[slot]
        view = dict(slot=slot, width=target[0], height=target[1],
                    K=(raster_scale @ inputs.K(slot)).tolist(), c2w=inputs.pose(slot).tolist())
        path = directory / f'photo_{slot}.png'
        with Image.open(frame['path']) as image:
            image.convert('RGB').resize(target, Image.Resampling.LANCZOS).save(path)
        views.append(view)
        sources.append(dict(slot=slot, source_frame=frame['source_frame'], photo=str(path)))
    return views, sources


def reference_measurements(path, views, sources, world_transform):
    """Project Pi3X samples from each matching source frame into the render raster."""
    with np.load(path, allow_pickle=False) as data:
        xyz, slots, ids = (data[key] for key in ('vertices', 'frame_slot', 'frame_indices'))
        if world_transform is not None and 'world_transform' in data:
            sample_transform = data['world_transform']
            if sample_transform.shape != (4, 4) or not np.allclose(sample_transform, world_transform, atol=1e-4):
                raise ValueError('Pi3X reference and camera world transforms differ')
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in 'fiu' or not np.isfinite(xyz).all() or
            slots.shape != (len(xyz),) or ids.ndim != 1 or
            slots.dtype.kind not in 'iu' or ids.dtype.kind not in 'iu' or
            np.any(slots < 0) or np.any(slots >= len(ids)) or len(set(ids.tolist())) != len(ids)):
        raise ValueError('Invalid Pi3X reference sample arrays')
    rows = []
    sample_ids = ids[slots]
    for view, source in zip(views, sources):
        pose = np.asarray(view['c2w'])
        points = xyz[sample_ids == source['source_frame']]
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        forward = local[:, 2] > 0
        points, local = points[forward], local[forward]
        pixels = local @ np.asarray(view['K']).T
        uv = pixels[:, :2] / pixels[:, 2:3]
        cells = uv / [view['width'], view['height']] * [6, 4]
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
