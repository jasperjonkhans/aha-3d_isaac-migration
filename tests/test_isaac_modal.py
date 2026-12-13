import json
import os
import shlex
import signal
import subprocess
import sys
import time
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from aha3d.isaac import kit, modal_runner, modal_worker, smoke
from aha3d.isaac.runner import _output_paths, _paths_for_revision


@pytest.mark.parametrize("minutes", [0, 11, 1.5, True])
def test_modal_entry_validates_budget_before_sdk(fake_modal, minutes):
    with pytest.raises(ValueError, match="1 to 10"), modal_runner.ModalRenderer(minutes=minutes):
        pytest.fail("entered with invalid budget")
    fake_modal.sdk.Sandbox.create.assert_not_called()


def test_modal_entry_requires_external_consent_and_optional_sdk(fake_modal, monkeypatch):
    monkeypatch.delenv("ACCEPT_EULA")
    with pytest.raises(ValueError, match="ACCEPT_EULA=Y"), modal_runner.ModalRenderer(minutes=1):
        pytest.fail("entered without consent")
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    for sdk in (None, SimpleNamespace(__version__="0.0.0")):
        monkeypatch.setitem(sys.modules, "modal", sdk)
        with pytest.raises(RuntimeError, match=r"pip install .*aha3d\[modal\]"), modal_runner.ModalRenderer(minutes=1):
            pytest.fail("entered without pinned SDK")
    assert fake_modal.events == []


def test_modal_reuses_one_sandbox_and_uploads_only_worker_and_structured_data(fake_modal, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/host/site-packages")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-credential")
    (tmp_path / ".env").write_text("not a real credential")
    request = smoke.smoke_request()
    request["scene"]["objects"][0]["shape"] = "box"
    with modal_runner.ModalRenderer(minutes=3) as renderer:
        assert fake_modal.events == []
        for i in [1, 2]:
            request["revision"] = f"r{i:03d}"
            directory = tmp_path / f"host revision {i}"
            directory.mkdir()
            assert renderer.evaluate(request, directory) == _paths_for_revision(request, directory)
            assert (directory / "scene.usda").read_bytes() == fake_modal.files[f"/tmp/aha3d-results/{i}/scene.usda"]
            with Image.open(directory / "view_7.png") as render:
                assert render.size == (320, 224)
                render.load()
            assert {path.name for path in directory.iterdir()} == {"scene.usda", "view_7.png", "view_2.png"}
            assert fake_modal.jobs[-1] == request
        fake_modal.sdk.Sandbox.create.assert_called_once_with(
            "sleep", "infinity", app="ephemeral app", image="projected image", gpu="L40S",
            timeout=180, cpu=8, memory=32768, workdir="/isaac-sim", env={"ACCEPT_EULA": "Y"},
            block_network=True, include_oidc_identity_token=False,
        )
    fake_modal.sdk.App.assert_called_once_with("aha3d-isaac", include_source=False)
    fake_modal.sdk.Image.from_registry.assert_called_once_with(
        "nvcr.io/nvidia/isaac-sim:6.2.0", setup_dockerfile_commands=[
            "ENTRYPOINT []", "ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
        ],
    )
    assert fake_modal.events == ["app entered", "sandbox terminated", "app exited"]
    assert set(fake_modal.uploads) == {f"/tmp/aha3d-isaac-src/aha3d/isaac/{name}.py"
                                for name in ("kit", "modal_worker", "runner", "scene", "smoke")}
    assert fake_modal.launch[:4] == ("runuser", "-u", "isaac-sim", "--")
    assert "./python.sh -u -m aha3d.isaac.modal_worker" in fake_modal.launch[-1]
    assert fake_modal.launch_kwargs == {"workdir": "/isaac-sim"}


def test_projected_worker_imports_under_python_sh_without_host_path(fake_modal, tmp_path):
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    for destination, content in fake_modal.uploads.items():
        path = tmp_path / Path(destination).relative_to("/tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    image = tmp_path / "isaac-sim"
    image.mkdir()
    (image / "isaacsim.py").write_text("""
import os

def SimulationApp(config):
    assert config == {'headless': True, 'multi_gpu': False, 'active_gpu': 0, 'enable_crashreporter': False}
    assert __debug__ and 'PRIVACY_CONSENT' not in os.environ and 'PRIVACY_USERID' not in os.environ
    print('projected Kit worker reached SimulationApp', flush=True)
    raise SystemExit(37)
""")
    python = image / "python.sh"
    python.write_text('#!/bin/sh\nexport PYTHONPATH="$PYTHONPATH:$PWD"\n'
                      f'exec {shlex.quote(sys.executable)} -S "$@"\n')
    python.chmod(0o700)
    launch = [arg.replace("/tmp/aha3d-isaac-src", str(tmp_path / "aha3d-isaac-src"))
              .replace("/tmp/aha3d-kit.log", shlex.quote(str(tmp_path / "kit-launch.log")))
              for arg in fake_modal.launch[4:]]
    # Exercise the actual fixed command after runuser without switching user on the test host.
    env = dict(os.environ, PYTHONPATH="/not/the/projection", PYTHONOPTIMIZE="1",
               PRIVACY_CONSENT="inherited", PRIVACY_USERID="inherited")
    result = subprocess.run(launch, cwd=image, env=env, check=False)
    assert result.returncode == 37
    assert (tmp_path / "kit-launch.log").read_text() == "projected Kit worker reached SimulationApp\n"


@pytest.mark.parametrize("invalid", ["extra", "revision", "path", "camera", "mesh", "nonfinite"])
def test_modal_rejects_non_declarative_requests_before_allocation(fake_modal, tmp_path, invalid):
    request = smoke.smoke_request()
    obj = request["scene"]["objects"][0]
    if invalid == "extra":
        request["source"] = "/local/photo.png"
    elif invalid == "revision":
        request["revision"] = "../../r001"
    elif invalid == "path":
        obj["id"] = "/local/asset.usda"
    elif invalid == "camera":
        request["views"][0]["K"][0][1] = 1
    elif invalid == "mesh":
        obj.update(shape="mesh", vertices=[[0, 0, 0]] * 3, faces=[[0, 1, 3]])
    else:
        obj["center"][0] = float("nan")
    with modal_runner.ModalRenderer(minutes=1) as renderer, pytest.raises(ValueError):
        renderer.evaluate(request, tmp_path)
    assert not fake_modal.jobs and not fake_modal.uploads and not fake_modal.events


def test_modal_smoke_downloads_local_artifacts_and_marker_errors(fake_modal, tmp_path):
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        result = renderer.smoke(tmp_path)
    assert fake_modal.jobs == [None]  # No scene or cameras uploaded for the synthetic smoke.
    assert result == dict(_paths_for_revision(smoke.smoke_request(), tmp_path), status="ok",
                          edited_scene=str(tmp_path / "scene_edited.usda"),
                          reprojection_errors_px={"7": {"red": 0.1, "blue": 0.25}, "2": {"red": 0.1, "blue": 0.25}})
    assert {path.name for path in tmp_path.iterdir()} == {"scene.usda", "scene_edited.usda", "view_7.png", "view_2.png"}
    assert (tmp_path / "scene_edited.usda").read_bytes() == fake_modal.files["/tmp/aha3d-results/1/scene_edited.usda"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["receipt", "revision", "missing", "invalid PNG", "worker", "smoke"])
def test_modal_rejects_bad_outputs_and_does_not_follow_receipt_paths(fake_modal, tmp_path, failure):
    def render(job, directory):
        fake_modal.render_artifacts(job, directory)
        path = f"{directory}/kit_receipt.json"
        if failure == "worker":
            del fake_modal.files[path]
            fake_modal.worker.poll = lambda: 5
            fake_modal.files["/tmp/aha3d-kit.log"] = b"Kit failed on startup"
        elif failure in {"receipt", "revision", "smoke"}:
            receipt = json.loads(fake_modal.files[path])
            if failure == "receipt":
                receipt["scene"] = "/untrusted/scene.usda"
            elif failure == "revision":
                receipt["revision"] = "r999"
            else:
                receipt["reprojection_errors_px"]["7"]["red"] = 4
            fake_modal.files[path] = json.dumps(receipt).encode()
        elif failure == "missing":
            del fake_modal.files[f"{directory}/view_2.png"]
        else:
            path = f"{directory}/view_2.png"
            fake_modal.files[path] = b"X" + fake_modal.files[path][1:]

    fake_modal.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="Modal Isaac"):
            if failure == "smoke":
                renderer.smoke(tmp_path)
            else:
                renderer.evaluate(smoke.smoke_request(), tmp_path)
        with pytest.raises(RuntimeError, match="prior render failure"):
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "/untrusted/scene.usda" not in fake_modal.reads
    assert not (tmp_path / "scene.usda").exists()
    if failure == "worker":
        assert (tmp_path / "kit.log").read_bytes() == b"Kit failed on startup"
    assert fake_modal.events[-2:] == ["sandbox terminated", "app exited"]


@pytest.mark.parametrize("artifact", ["scene.usda", "view_7.png", "view_2.png", "scene_edited.usda"])
def test_modal_rejects_truncated_transfer_even_with_valid_header(fake_modal, tmp_path, artifact):
    def render(job, directory):
        fake_modal.render_artifacts(job, directory)
        path = f"{directory}/{artifact}"
        fake_modal.files[path] = fake_modal.files[path][:len(fake_modal.files[path]) // 2]

    fake_modal.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match=rf"Incomplete Modal Isaac artifact transfer: {artifact}"):
            if artifact == "scene_edited.usda":
                renderer.smoke(tmp_path)
            else:
                renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sizes", [None, {"scene.usda": 20}, {"scene.usda": True, "view_7.png": 1, "view_2.png": 1}])
def test_modal_rejects_missing_or_invalid_artifact_byte_counts(fake_modal, tmp_path, sizes):
    def render(job, directory):
        fake_modal.render_artifacts(job, directory)
        path = f"{directory}/kit_receipt.json"
        receipt = json.loads(fake_modal.files[path])
        del receipt["artifact_bytes"]
        if sizes is not None:
            receipt["artifact_bytes"] = sizes
        fake_modal.files[path] = json.dumps(receipt).encode()

    fake_modal.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="valid artifact byte counts"):
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert not list(tmp_path.iterdir())
    assert not any(path.endswith((".usda", ".png")) for path in fake_modal.reads)


def test_modal_worker_exit_without_kit_log_uses_safe_fallback(fake_modal, tmp_path):
    fake_modal.render = lambda *_: None
    fake_modal.worker.poll = lambda: 5
    read_bytes = fake_modal.fs.read_bytes

    def read(remote):
        if remote == modal_worker._LOG:
            raise RuntimeError("credential in raw SDK exception")
        return read_bytes(remote)

    fake_modal.fs.read_bytes = read
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="exited with status 5.*No Kit log was available") as exc:
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "credential" not in str(exc.value)
    assert not list(tmp_path.iterdir())


def test_modal_app_exit_does_not_report_host_or_cleanup_errors(fake_modal, tmp_path):
    fake_modal.box.terminate = Mock(side_effect=RuntimeError("private SDK detail"))
    with pytest.raises(ValueError, match="private host detail"), modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
        raise ValueError("private host detail")
    fake_modal.box.terminate.assert_called_once_with(wait=True)
    assert fake_modal.events[-1] == "app exited"
    assert fake_modal.app_exception is None


@pytest.mark.parametrize("failure", [RuntimeError("raw SDK detail"), KeyboardInterrupt()])
def test_modal_terminates_after_setup_failure_or_interruption(fake_modal, tmp_path, failure):
    fake_modal.fs.copy_from_local = Mock(side_effect=failure)
    with pytest.raises(type(failure)) as error, modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "raw SDK detail" not in str(error.value)
    assert fake_modal.events == ["app entered", "sandbox terminated", "app exited"]
    fake_modal.sdk.Sandbox.create.assert_called_once()


@pytest.mark.parametrize("when", ["idle", "render"])
def test_modal_total_deadline_covers_render_polling_and_host_wait(fake_modal, tmp_path, monkeypatch, when):
    clock = [0]
    monkeypatch.setattr(modal_runner, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda _: clock.__setitem__(0, 61),
    ))
    with pytest.raises(TimeoutError, match="shared 1-minute"), modal_runner.ModalRenderer(minutes=1) as renderer:
        if when == "idle":
            renderer.evaluate(smoke.smoke_request(), tmp_path)
            clock[0] = 61
            (tmp_path / "next").mkdir()
            renderer.evaluate(smoke.smoke_request(), tmp_path / "next")
        else:
            fake_modal.render = lambda *_: None
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert len(fake_modal.jobs) == 1
    fake_modal.sdk.Sandbox.create.assert_called_once()
    assert fake_modal.events[-2:] == ["sandbox terminated", "app exited"]


@pytest.mark.parametrize("operation", ["filesystem", "exec wait"])
def test_modal_deadline_interrupts_stuck_sdk_wait(fake_modal, tmp_path, monkeypatch, operation):
    clock = Mock(side_effect=chain([0], repeat(59.95)))
    monkeypatch.setattr(modal_runner, "time", SimpleNamespace(monotonic=clock))
    cancellation_waits = []

    def stuck(*_):
        try:
            time.sleep(5)
        except BaseException:
            # The pinned SDK's sync adapter catches the interrupt and waits again for cancellation.
            cancellation_waits.append(True)
            time.sleep(5)
            raise

    if operation == "filesystem":
        fake_modal.fs.copy_from_local = stuck
    else:
        fake_modal.box.exec = Mock(return_value=SimpleNamespace(wait=stuck))
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="shared 1-minute"), modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert time.monotonic() - started < 2
    assert cancellation_waits == [True]
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
    assert not list(tmp_path.iterdir())
    assert fake_modal.events == ["app entered", "sandbox terminated", "app exited"]
    fake_modal.sdk.Sandbox.create.assert_called_once()


def test_modal_bounds_diagnostics_and_cleanup_without_masking_render_error(fake_modal, tmp_path, monkeypatch):
    monkeypatch.setattr(modal_runner, "_AUXILIARY_WAIT_SECONDS", 0.05)
    fake_modal.render = lambda *_: None
    fake_modal.worker.poll = lambda: 5
    read_bytes = fake_modal.fs.read_bytes

    def read(remote):
        if remote == modal_worker._LOG:
            time.sleep(5)
        return read_bytes(remote)

    fake_modal.fs.read_bytes = read
    fake_modal.box.terminate = Mock(side_effect=lambda **_: time.sleep(5))
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="worker exited with status 5.*No Kit log"), \
            modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert time.monotonic() - started < 2
    fake_modal.box.terminate.assert_called_once_with(wait=True)
    assert fake_modal.events == ["app entered", "app exited"]
    assert not list(tmp_path.iterdir())


def test_modal_preserves_existing_alarm(fake_modal):
    def host_alarm(*_):
        pytest.fail("Unexpected host alarm")

    previous = signal.signal(signal.SIGALRM, host_alarm)
    signal.setitimer(signal.ITIMER_REAL, 10)
    try:
        with pytest.raises(RuntimeError, match="existing SIGALRM"), modal_runner.ModalRenderer(minutes=1):
            pytest.fail("Acquired a renderer with an active host alarm")
        assert signal.getsignal(signal.SIGALRM) is host_alarm
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 10
        assert fake_modal.events == []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_modal_does_not_overwrite_artifacts(fake_modal, tmp_path):
    existing = tmp_path / "scene.usda"
    existing.write_bytes(b"preserve")
    with pytest.raises(FileExistsError), modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert existing.read_bytes() == b"preserve"
    assert fake_modal.events == []


def test_kit_worker_serves_multiple_jobs_and_runs_actual_smoke_checks(tmp_path, monkeypatch):
    Usd = pytest.importorskip("pxr.Usd")
    results = tmp_path / "results"
    monkeypatch.setattr(modal_worker, "_RESULTS", results)
    monkeypatch.setattr(modal_worker, "_REQUEST", str(tmp_path / "request-{}.json"))
    monkeypatch.setattr(modal_worker, "time", SimpleNamespace(sleep=Mock(side_effect=StopIteration)))
    request = smoke.smoke_request()
    first = dict(request, revision="r011", scene=dict(request["scene"], objects=[request["scene"]["objects"][0]]))
    second = dict(request, revision="r012", scene=dict(request["scene"], objects=[request["scene"]["objects"][1]]))
    for number, job in enumerate([first, second, None], 1):
        (tmp_path / f"request-{number}.json").write_text(json.dumps(job))

    app = object()
    stages = Mock(side_effect=Usd.Stage.CreateInMemory)
    monkeypatch.setattr(kit, "_new_stage", stages)

    def draw_calibrated_markers(kit_app, stage, true_path, view, output):
        from pxr import Gf, UsdGeom

        assert kit_app is app
        camera = UsdGeom.Camera.Get(stage, true_path)
        world_to_usd_camera = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        image = Image.new("RGB", (view["width"], view["height"]))
        draw = ImageDraw.Draw(image)
        (fx, _, cx), (_, fy, cy), _ = view["K"]
        for name in ("red", "blue"):
            prim = stage.GetPrimAtPath(f"/World/Objects/{name}")
            if prim:
                center = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                x, y, z = world_to_usd_camera.Transform(Gf.Vec3d(center))
                u, v = round(cx - fx * x / z), round(cy + fy * y / z)
                draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=name)
        image.save(output)

    monkeypatch.setattr(kit, "_render_view", draw_calibrated_markers)
    with pytest.raises(StopIteration):
        modal_worker._serve(app)
    assert stages.call_count == 3
    for number, revision, marker in [(1, "r011", "red"), (2, "r012", "blue")]:
        receipt = json.loads((results / str(number) / "kit_receipt.json").read_text())
        assert receipt["revision"] == revision
        stage = Usd.Stage.Open(receipt["scene"])
        assert [p.GetName() for p in stage.GetPrimAtPath("/World/Objects").GetChildren()] == [marker]
        assert receipt["artifact_bytes"] == {path.name: path.stat().st_size for path in _output_paths(receipt)}
    receipt = json.loads((results / "3" / "kit_receipt.json").read_text())
    assert receipt["status"] == "ok"
    paths = [*_output_paths(receipt), Path(receipt["edited_scene"])]
    assert receipt["artifact_bytes"] == {path.name: path.stat().st_size for path in paths}
    assert all(0 <= error < 1 for row in receipt["reprojection_errors_px"].values() for error in row.values())
    assert not list(results.glob("*/receipt.pending"))
