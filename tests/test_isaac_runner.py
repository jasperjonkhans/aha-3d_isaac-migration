import fcntl
import json
import shlex
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from aha3d.isaac import runner
from aha3d.isaac.kit import _capture_rgb, render_projection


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


def test_installed_worker_imports_kit_usd_instead_of_host_packages(revision, tmp_path, monkeypatch):
    request, directory = revision
    host = tmp_path / "host site-packages"
    worker = host / "aha3d" / "isaac"
    worker.mkdir(parents=True)
    for module in ("kit.py", "runner.py"):
        shutil.copy(Path(runner.__file__).with_name(module), worker)
    (host / "pxr.py").write_text("raise RuntimeError('host USD leaked into Kit')")
    monkeypatch.setattr(runner, "__file__", str(worker / "runner.py"))
    monkeypatch.setenv("PYTHONPATH", str(host))

    # Emulate python.sh adding Kit modules, then run the real worker up to app startup.
    (tmp_path / "pxr.py").write_text("source = 'Kit USD'")
    (tmp_path / "isaacsim.py").write_text("""
from pxr import source
def SimulationApp(config):
    print(source, config["active_gpu"])
    raise SystemExit(2)
""")
    executable = tmp_path / "python.sh"
    executable.write_text('#!/bin/sh\nexport PYTHONPATH="$PYTHONPATH:$(dirname "$0")"\n'
                          f'exec {shlex.quote(sys.executable)} -S "$@"\n')
    executable.chmod(0o700)
    with pytest.raises(RuntimeError, match="Isaac Sim failed"):
        runner.evaluate(request, directory, isaac_python=str(executable), gpu=3)
    assert (directory / "kit.log").read_text() == "Kit USD 3\n"


@pytest.mark.parametrize("failure, message", [
    ("exit", "Isaac Sim failed.*kit.log"),
    ("no_receipt", "Invalid Isaac Sim output.*kit_receipt.json"),
    ("wrong_revision", "receipt does not match"),
    ("no_render", "missing or empty artifact.*view_2.png"),
])
def test_evaluate_rejects_failed_or_incomplete_kit(revision, monkeypatch, failure, message):
    request, directory = revision

    def popen(command, **kwargs):
        process = SimpleNamespace(wait=lambda *, timeout: 4 if failure == "exit" else 0)
        if failure == "no_receipt":
            return process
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
        return process

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError, match=message):
        runner.evaluate(request, directory, isaac_python="unused", gpu=0)


def test_evaluate_times_out_and_kills_kit_process_group(revision, tmp_path, monkeypatch):
    request, directory = revision
    monkeypatch.setattr(runner, "_KIT_STARTUP_SHUTDOWN_SECONDS", 1)
    monkeypatch.setattr(runner, "_KIT_VIEW_TIMEOUT_SECONDS", 0)
    executable = tmp_path / "blocked python.sh"
    executable.write_text(f"#!{sys.executable}\n" + '''
import fcntl, subprocess, sys
from pathlib import Path
lock_path = Path(sys.argv[4]).with_name("worker.lock")
with lock_path.open("xb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                             pass_fds=(lock.fileno(),))
    print("Kit descendant started", flush=True)
    child.wait()
''')
    executable.chmod(0o700)
    log = directory / "kit.log"
    with pytest.raises(TimeoutError, match=r"timed out for r007 after 1s") as error:
        runner.evaluate(request, directory, isaac_python=str(executable), gpu=0)
    assert str(log) in str(error.value)
    assert "Kit descendant started" in log.read_text()

    # The descendant inherits the held lock; killing only the launcher leaves it held.
    deadline = time.monotonic() + 2
    with (directory / "worker.lock").open("rb") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("Kit descendant kept running after the revision timed out")
                time.sleep(0.01)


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
    (width, height), focal, affine = render_projection(view)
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
        render_projection(view)


@pytest.mark.parametrize("wrong_size", [False, True])
def test_rgb_capture_handles_unavailable_frames_and_releases_product(monkeypatch, wrong_size):
    app, omni = Mock(), Mock()
    rep = omni.replicator.core
    for name, module in (("omni", omni), ("omni.replicator", omni.replicator), ("omni.replicator.core", rep)):
        monkeypatch.setitem(sys.modules, name, module)
    rgb = rep.annotators.get.return_value
    product = rep.create.render_product.return_value
    pixels = np.full((3, 5, 4), [11, 22, 33, 255], dtype=np.uint8)
    rgb.get_data.side_effect = [None, np.empty(0), *([pixels] * 6)]
    if wrong_size:
        with pytest.raises(RuntimeError, match="uint8 RGB"):
            _capture_rgb(app, "/Camera", (3, 5))
    else:
        image = _capture_rgb(app, "/Camera", (5, 3))
        assert image.size == (5, 3) and image.getpixel((0, 0)) == (11, 22, 33)
        assert rep.orchestrator.step.call_count == 8
    rgb.attach.assert_called_once_with(product)
    rgb.detach.assert_called_once_with()
    product.destroy.assert_called_once_with()
