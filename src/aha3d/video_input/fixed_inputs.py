"""Validated RGB/camera observations shared by the fixed video stages."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from aha3d.io import file_key, file_record, read
from aha3d.preview_size import blender_preview_size
from aha3d.video_input.frames import source_intrinsics


def _check_matrix(value, size, name, slot):
    # Check JSON types before NumPy can silently coerce strings and booleans.
    if (not isinstance(value, list) or len(value) != size or
            any(not isinstance(row, list) or len(row) != size or
                any(type(x) not in (int, float) for x in row) for row in value)):
        raise ValueError(f'Expected a numeric {size}x{size} camera {name} matrix at slot {slot}')


class Inputs:
    def __init__(self, frames, cameras):
        self.frames_path, self.cameras_path = Path(frames).resolve(), Path(cameras).resolve()
        self.manifest, self.cameras = read(self.frames_path), read(self.cameras_path)
        for label, data in (('manifest', self.manifest), ('cameras', self.cameras)):
            if (not isinstance(data, dict) or not isinstance(data.get('frames'), list) or
                    any(not isinstance(row, dict) for row in data['frames'])):
                raise ValueError(f'Expected {label}.frames to be an array of objects')
        self.frames = [dict(f) for f in self.manifest['frames']]
        size = self.manifest.get('size_wh')
        if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
            raise ValueError('Invalid source raster')
        self.size = tuple(size)
        if not self.frames or len(self.frames) != len(self.cameras['frames']):
            raise ValueError('Empty or mismatched frame/camera counts')
        ids, timelines, images = [], [], []
        for slot, (frame, camera) in enumerate(zip(self.frames, self.cameras['frames'])):
            identity = frame.get('source_frame')
            if (type(identity) is not int or identity < 0 or
                    type(camera.get('source_frame')) is not int or camera['source_frame'] != identity or
                    any(type(row.get('slot', slot)) is not int or row.get('slot', slot) != slot for row in (frame, camera))):
                raise ValueError('Source frame identity/order differs from camera frame identity')
            ids.append(identity)
            timeline = frame.get('timeline_frame', identity + 1)
            if type(timeline) is not int or timeline <= 0:
                raise ValueError('Invalid timeline frame identity')
            timelines.append(timeline)
            frame.update(slot=slot, timeline_frame=timeline)
            if not isinstance(frame.get('path'), str) or not frame['path']:
                raise ValueError(f'Expected an image path at slot {slot}')
            path = Path(frame['path'])
            path = path if path.is_absolute() else self.frames_path.parent / path
            path = path.resolve()
            with Image.open(path) as image:
                if image.size != self.size:
                    raise ValueError('Source frame raster differs: ' + str(path))
            actual = file_record(path)
            if frame.get('file') and frame['file'] != actual:
                raise ValueError('Source image metadata differs: ' + str(path))
            frame.update(path=str(path), file=actual)
            images.append(dict(slot=slot, source_frame=identity, file=actual))
            _check_matrix(camera.get('c2w'), 4, 'pose', slot)
            _check_matrix(camera.get('intrinsics_source', camera.get('intrinsics')), 3, 'intrinsics', slot)
            try:
                pose = self.pose(slot)
                k = self.K(slot)
            except OverflowError as exc:
                raise ValueError(f'Camera values out of range at slot {slot}') from exc
            if (not np.isfinite(pose).all() or
                    not np.array_equal(pose[3], [0, 0, 0, 1]) or
                    not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4) or
                    not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
                raise ValueError(f'Invalid rigid camera pose at slot {slot}')
            if not np.isfinite(k).all() or not np.array_equal(k[2], [0, 0, 1]):
                raise ValueError(f'Expected finite camera intrinsics with last row [0, 0, 1] at slot {slot}')
            if k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] != 0 or k[1, 0] != 0:
                raise ValueError(f'Invalid camera intrinsics at slot {slot}, expected positive focal lengths and no skew')
        if ids != sorted(set(ids)) or timelines != sorted(set(timelines)):
            raise ValueError('Duplicate or unordered frame identity')
        self.binding = dict(frames_file=file_record(self.frames_path), cameras_file=file_record(self.cameras_path), images=images)

    def K(self, slot):
        return np.asarray(source_intrinsics(self.cameras, self.size, slot), float)

    def pose(self, slot):
        return np.asarray(self.cameras['frames'][slot]['c2w'], float)


def load_inputs(frames, cameras):
    return Inputs(frames, cameras)


def diagnostic_scale(size):
    """Diagnostic raster (short side at most 720 px) and its per-axis factor from the source."""
    capped = blender_preview_size(*size)
    return capped, (capped[0] / size[0], capped[1] / size[1])


def scale_box(box, scale):
    return [box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1]]


def diagnostic_frame_directory(directory, size):
    return Path(directory) / ('%dx%d' % size)


def diagnostic_frame_path(frame, directory):
    return directory / ('%06d_%s.png' % (frame['source_frame'], file_key(frame['path'])))


class DiagnosticFrames:
    """Resize a source frame when a diagnostic first asks for its slot."""

    def __init__(self, frames, size, directory):
        self.source = frames
        self.size = size
        self.directory = directory
        self.cache = {}
        directory.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, slot):
        if isinstance(slot, slice):
            return [self[i] for i in range(*slot.indices(len(self)))]
        if slot in self.cache:
            return self.cache[slot]
        frame = self.source[slot]
        path = diagnostic_frame_path(frame, self.directory)
        if not path.exists():
            with NamedTemporaryFile(dir=self.directory, suffix='.png', delete=False) as stream:
                partial = Path(stream.name)
            try:
                with Image.open(frame['path']) as image:
                    image.draft('RGB', self.size)
                    image.convert('RGB').resize(self.size, Image.Resampling.LANCZOS, reducing_gap=2).save(partial, compress_level=1)
                try:
                    path.hardlink_to(partial)
                except FileExistsError:
                    pass  # A concurrent request published the same frame first.
            finally:
                partial.unlink(missing_ok=True)
        resized = dict(frame, path=str(path), file=file_record(path), native_path=frame['path'])
        self.cache[slot] = resized
        return resized


class DiagnosticInputs:
    """Same observations and binding; frames and K resampled to the diagnostic raster."""

    def __init__(self, data, directory):
        self.native = data
        self.size, self.scale = diagnostic_scale(data.size)
        for name in ('frames_path', 'cameras_path', 'manifest', 'cameras', 'binding'):
            setattr(self, name, getattr(data, name))
        folder = diagnostic_frame_directory(directory, self.size)
        self.frames = DiagnosticFrames(data.frames, self.size, folder)

    def K(self, slot):
        return np.diag([*self.scale, 1.]) @ self.native.K(slot)

    def pose(self, slot):
        return self.native.pose(slot)


def diagnostic_inputs(data, directory):
    """Create a bounded calibrated copy on first use of each diagnostic frame."""
    return data if diagnostic_scale(data.size)[0] == tuple(data.size) else DiagnosticInputs(data, directory)
