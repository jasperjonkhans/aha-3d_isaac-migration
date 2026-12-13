"""The standalone frame extractor also keeps prepared Pi3X inputs read-only."""
import json

import pytest
from PIL import Image

from aha3d.io import file_record
from aha3d.video_input.frames import extract


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / 'photo.png'
    Image.new('RGB', (12, 8), (10, 20, 30)).save(source)
    path = tmp_path / 'pi3x' / 'inputs.json'
    path.parent.mkdir()
    path.write_text(json.dumps({
        'source': str(source), 'source_kind': 'image', 'source_file': file_record(source),
        'frame_indices': [0], 'timestamps_seconds': [0.0], 'original_size_wh': [12, 8],
        'source_fps': None, 'source_frame_count': 1,
    }))
    return path


def test_extract_rejects_dangling_output_link(tmp_path, bundle):
    out = tmp_path / 'source_frames'
    out.symlink_to(bundle.parent / 'new', target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        extract(bundle, out)
    assert out.is_symlink() and not out.exists()
    assert list(bundle.parent.iterdir()) == [bundle]


def test_extract_rejects_parent_alias_into_bundle(tmp_path, bundle):
    alias = tmp_path / 'run'
    alias.symlink_to(bundle.parent, target_is_directory=True)
    with pytest.raises(ValueError, match='outside the prepared Pi3X bundle'):
        extract(bundle, alias / 'source_frames')
    assert list(bundle.parent.iterdir()) == [bundle]


def test_extract_uses_fresh_external_directory(tmp_path, bundle):
    out = tmp_path / 'run' / 'source_frames'
    manifest = extract(bundle, out)
    assert json.loads((out / 'manifest.json').read_text()) == manifest
    with Image.open(manifest['frames'][0]['path']) as image:
        assert image.size == (12, 8) and image.getpixel((0, 0)) == (10, 20, 30)
    assert list(bundle.parent.iterdir()) == [bundle]
    with pytest.raises(ValueError, match='already exists'):
        extract(bundle, out)
