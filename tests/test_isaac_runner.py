import json
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from aha3d.isaac import runner
from aha3d.isaac.kit import _render_projection


@pytest.fixture
def revision(tmp_path):
    directory = tmp_path / "revision with spaces"
    directory.mkdir()
    request = {
        "revision": "r007", "scene": {"objects": [], "lights": []},
        "views": [
            {"slot": 7, "width": 120, "height": 92,
             "K": [[93, 0, 27.25], [0, 137, 71.5], [0, 0, 1]]},
            {"slot": 2, "width": 22, "height": 15},
        ],
    }
    return request, directory


def test_evaluate_launches_standalone_worker_and_reads_receipt(revision, tmp_path):
    request, directory = revision
    executable = tmp_path / "fake isaac python.sh"
    executable.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
assert sys.argv[1:4] == ["-u", "-m", "aha3d.isaac.kit"]
assert sys.argv[5:] == ["3"]
assert (Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) / "aha3d/isaac/kit.py").is_file()
request_path = Path(sys.argv[4])
request = json.loads(request_path.read_text())
assert request["revision"] == "r007" and request["views"][0]["K"][1][1] == 137
scene = request_path.with_name("scene.usda")
scene.write_text("fake scene")
renders = []
for view in request["views"]:
    path = request_path.with_name(f"view_{view['slot']}.png")
    path.write_text("fake render")
    renders.append({"slot": view["slot"], "path": str(path)})
request_path.with_name("kit_receipt.json").write_text(json.dumps({
    "revision": request["revision"], "scene": str(scene), "renders": renders,
}))
print("fake Kit exit")
''')
    executable.chmod(0o700)
    assert runner.evaluate(request, directory, isaac_python=str(executable), gpu=3) == {
        "revision": "r007",
        "scene": str(directory / "scene.usda"),
        "renders": [{"slot": slot, "path": str(directory / f"view_{slot}.png")} for slot in (7, 2)],
    }
    assert json.loads((directory / "kit_request.json").read_text()) == request
    assert (directory / "kit.log").read_text() == "fake Kit exit\n"


@pytest.mark.parametrize("failure, message", [
    ("exit", "Isaac Sim failed.*kit.log"),
    ("no_receipt", "Invalid Isaac Sim output.*kit_receipt.json"),
    ("wrong_revision", "receipt does not match"),
    ("no_render", "missing or empty artifact.*view_2.png"),
])
def test_evaluate_rejects_failed_or_incomplete_kit(revision, monkeypatch, failure, message):
    request, directory = revision

    def run(command, **kwargs):
        if failure == "no_receipt":
            return
        scene = directory / "scene.usda"
        scene.write_text("fake scene")
        for slot in (7, 2):
            if slot != 2 or failure != "no_render":
                (directory / f"view_{slot}.png").write_text("fake render")
        (directory / "kit_receipt.json").write_text(json.dumps({
            "revision": "r006" if failure == "wrong_revision" else "r007",
            "scene": str(scene),
            "renders": [{"slot": slot, "path": str(directory / f"view_{slot}.png")} for slot in (7, 2)],
        }))
        if failure == "exit":
            raise subprocess.CalledProcessError(4, command)

    monkeypatch.setattr(runner.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=message):
        runner.evaluate(request, directory, isaac_python="unused", gpu=0)


def test_evaluate_never_overwrites_a_prior_artifact(revision):
    request, directory = revision
    scene = directory / "scene.usda"
    scene.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="scene.usda"):
        runner.evaluate(request, directory, isaac_python="unused", gpu=0)
    assert scene.read_bytes() == b"keep"
    assert not (directory / "kit_request.json").exists()


def test_render_projection_remaps_asymmetric_opencv_pixel_centers(revision):
    request, _ = revision
    view = request["views"][0]
    (width, height), focal, affine = _render_projection(view)
    assert focal == 137
    # Linear ramp in source pixel indices; its samples expose flips, scale and half-pixel errors.
    yy, xx = np.indices((height, width))
    source = Image.fromarray((xx + 3 * yy).astype(np.float32))
    remapped = source.transform((view["width"], view["height"]), Image.Transform.AFFINE,
                                affine, resample=Image.Resampling.BICUBIC)
    for u, v in ((0, 0), (119, 0), (0, 91), (119, 91), (47, 31)):
        x = width / 2 + 137 * ((u - 27.25) / 93) - 0.5
        y = height / 2 + 137 * ((v - 71.5) / 137) - 0.5
        assert remapped.getpixel((u, v)) == pytest.approx(x + 3 * y, abs=0.11)


def test_render_projection_refuses_overscan_beyond_texture_limit(revision):
    request, _ = revision
    view = request["views"][0]
    view["K"][0][0] = 0.01
    with pytest.raises(ValueError, match="View 7.*overscan"):
        _render_projection(view)
