import io
import json
import os
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from aha3d.isaac import kit, modal_runner, modal_worker, smoke
from aha3d.isaac.runner import _output_paths, _paths_for_revision

_SCENE = b'#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n}\n'
_EDITED_SCENE = _SCENE.replace(b'{\n}', b'{\n    double3 xformOp:translate = (2, 3, 4)\n}')


class FakeNotFound(Exception):
    pass


class FakeTimeout(Exception):
    pass


class FakeModal:
    def __init__(self):
        self.events = []
        self.jobs = []
        self.files = {}
        self.uploads = {}
        self.reads = []
        self.worker = SimpleNamespace(poll=lambda: None)
        self.render = self.render_artifacts
        self.app_exception = None
        self.fs = SimpleNamespace(copy_from_local=self.copy_from_local, write_text=self.write_text,
                                  read_bytes=self.read_bytes)
        self.box = SimpleNamespace(filesystem=self.fs, exec=self.exec, terminate=self.terminate)
        self.sdk = SimpleNamespace(
            __version__="1.7.0", App=Mock(return_value=SimpleNamespace(run=self.app)),
            Image=SimpleNamespace(from_registry=Mock(return_value="projected image")),
            Sandbox=SimpleNamespace(create=Mock(return_value=self.box)),
            exception=SimpleNamespace(SandboxFilesystemNotFoundError=FakeNotFound,
                                      SandboxTimeoutError=FakeTimeout),
        )

    @contextmanager
    def app(self):
        self.events.append("app entered")
        try:
            yield "ephemeral app"
        except BaseException as exc:
            self.app_exception = exc
            raise
        finally:
            self.events.append("app exited")

    def terminate(self, *, wait):
        assert wait is True
        self.events.append("sandbox terminated")

    def copy_from_local(self, source, remote):
        self.uploads[remote] = source.read_bytes()

    def write_text(self, text, remote):
        assert remote.endswith(".json.pending")
        self.files[remote] = text

    def read_bytes(self, remote):
        self.reads.append(remote)
        if remote not in self.files:
            raise FakeNotFound(remote)
        return self.files[remote]

    def exec(self, *args, **kwargs):
        if args[0] == "chmod":
            assert args == ("chmod", "-R", "u=rwX,go=rX", "/tmp/aha3d-isaac-src")
            assert len(self.uploads) == 5
            self.source_modes_set = True
            return SimpleNamespace(wait=lambda: 0)
        if args[:2] == ("/bin/sh", "-ec"):
            assert args[2:4] == ('chown -- isaac-sim "$1"; chmod 0600 -- "$1"; exec mv -- "$1" "$2"', "sh")
            pending, ready = args[4:]
            self.jobs.append(json.loads(self.files.pop(pending)))
            assert ready == f"/tmp/aha3d-request-{len(self.jobs)}.json"
            self.render(self.jobs[-1], f"/tmp/aha3d-results/{len(self.jobs)}")
            return SimpleNamespace(wait=lambda: 0)
        assert self.source_modes_set
        self.launch = args
        self.launch_kwargs = kwargs
        return self.worker

    def render_artifacts(self, job, directory):
        request = smoke.smoke_request() if job is None else job
        receipt = {
            "revision": request["revision"], "scene": f"{directory}/scene.usda",
            "renders": [{"slot": view["slot"], "path": f"{directory}/view_{view['slot']}.png"}
                        for view in request["views"]],
        }
        self.files[receipt["scene"]] = _SCENE
        paths = _output_paths(receipt)
        for view, render in zip(request["views"], receipt["renders"], strict=True):
            output = io.BytesIO()
            Image.new("RGB", (view["width"], view["height"]), "blue").save(output, format="PNG")
            self.files[render["path"]] = output.getvalue()
        if job is None:
            edited = f"{directory}/scene_edited.usda"
            receipt.update(status="ok", edited_scene=edited, reprojection_errors_px={
                str(view["slot"]): {"red": 0.1, "blue": 0.25} for view in request["views"]
            })
            self.files[edited] = _EDITED_SCENE
            paths.append(Path(edited))
        receipt["artifact_bytes"] = {path.name: len(self.files[str(path)]) for path in paths}
        self.files[f"{directory}/kit_receipt.json"] = json.dumps(receipt).encode()


@pytest.fixture
def fake(monkeypatch):
    runtime = FakeModal()
    monkeypatch.setitem(sys.modules, "modal", runtime.sdk)
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    return runtime


@pytest.mark.parametrize("minutes", [0, 11, 1.5, True])
def test_modal_entry_validates_budget_before_sdk(fake, minutes):
    with pytest.raises(ValueError, match="1 to 10"), modal_runner.ModalRenderer(minutes=minutes):
        pytest.fail("entered with invalid budget")
    fake.sdk.Sandbox.create.assert_not_called()


def test_modal_entry_requires_external_consent_and_optional_sdk(fake, monkeypatch):
    monkeypatch.delenv("ACCEPT_EULA")
    with pytest.raises(ValueError, match="ACCEPT_EULA=Y"), modal_runner.ModalRenderer(minutes=1):
        pytest.fail("entered without consent")
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    for sdk in (None, SimpleNamespace(__version__="0.0.0")):
        monkeypatch.setitem(sys.modules, "modal", sdk)
        with pytest.raises(RuntimeError, match=r"pip install .*aha3d\[modal\]"), modal_runner.ModalRenderer(minutes=1):
            pytest.fail("entered without pinned SDK")
    assert fake.events == []


def test_modal_reuses_one_sandbox_and_uploads_only_worker_and_structured_data(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/host/site-packages")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-credential")
    (tmp_path / ".env").write_text("not a real credential")
    request = smoke.smoke_request()
    request["scene"]["objects"][0]["shape"] = "box"
    with modal_runner.ModalRenderer(minutes=3) as renderer:
        assert fake.events == []
        for i in [1, 2]:
            request["revision"] = f"r{i:03d}"
            directory = tmp_path / f"host revision {i}"
            directory.mkdir()
            assert renderer.evaluate(request, directory) == _paths_for_revision(request, directory)
            assert (directory / "scene.usda").read_bytes() == _SCENE
            with Image.open(directory / "view_7.png") as render:
                assert render.size == (320, 224)
                render.load()
            assert {path.name for path in directory.iterdir()} == {"scene.usda", "view_7.png", "view_2.png"}
            assert fake.jobs[-1] == request
        fake.sdk.Sandbox.create.assert_called_once_with(
            "sleep", "infinity", app="ephemeral app", image="projected image", gpu="L40S",
            timeout=180, cpu=8, memory=32768, workdir="/isaac-sim", env={"ACCEPT_EULA": "Y"},
            block_network=True, include_oidc_identity_token=False,
        )
    fake.sdk.App.assert_called_once_with("aha3d-isaac", include_source=False)
    fake.sdk.Image.from_registry.assert_called_once_with(
        "nvcr.io/nvidia/isaac-sim:6.2.0", setup_dockerfile_commands=[
            "ENTRYPOINT []", "ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
        ],
    )
    assert fake.events == ["app entered", "sandbox terminated", "app exited"]
    assert set(fake.uploads) == {f"/tmp/aha3d-isaac-src/aha3d/isaac/{name}.py"
                                for name in ("kit", "modal_worker", "runner", "scene", "smoke")}
    assert fake.launch[:4] == ("runuser", "-u", "isaac-sim", "--")
    assert "./python.sh -u -m aha3d.isaac.modal_worker" in fake.launch[-1]
    assert fake.launch_kwargs == {"workdir": "/isaac-sim"}


def test_projected_worker_imports_under_python_sh_without_host_path(fake, tmp_path):
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    for destination, content in fake.uploads.items():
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
              for arg in fake.launch[4:]]
    # Exercise the actual fixed command after runuser without switching user on the test host.
    env = dict(os.environ, PYTHONPATH="/not/the/projection", PYTHONOPTIMIZE="1",
               PRIVACY_CONSENT="inherited", PRIVACY_USERID="inherited")
    result = subprocess.run(launch, cwd=image, env=env, check=False)
    assert result.returncode == 37
    assert (tmp_path / "kit-launch.log").read_text() == "projected Kit worker reached SimulationApp\n"


@pytest.mark.parametrize("invalid", ["extra", "revision", "path", "camera", "mesh", "nonfinite"])
def test_modal_rejects_non_declarative_requests_before_allocation(fake, tmp_path, invalid):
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
    assert not fake.jobs and not fake.uploads and not fake.events


def test_modal_smoke_downloads_local_artifacts_and_marker_errors(fake, tmp_path):
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        result = renderer.smoke(tmp_path)
    assert fake.jobs == [None]  # No scene or cameras uploaded for the synthetic smoke.
    assert result == dict(_paths_for_revision(smoke.smoke_request(), tmp_path), status="ok",
                          edited_scene=str(tmp_path / "scene_edited.usda"),
                          reprojection_errors_px={"7": {"red": 0.1, "blue": 0.25}, "2": {"red": 0.1, "blue": 0.25}})
    assert {path.name for path in tmp_path.iterdir()} == {"scene.usda", "scene_edited.usda", "view_7.png", "view_2.png"}
    assert (tmp_path / "scene_edited.usda").read_bytes() == _EDITED_SCENE
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["receipt", "revision", "missing", "invalid PNG", "worker", "smoke"])
def test_modal_rejects_bad_outputs_and_does_not_follow_receipt_paths(fake, tmp_path, failure):
    def render(job, directory):
        fake.render_artifacts(job, directory)
        path = f"{directory}/kit_receipt.json"
        if failure == "worker":
            del fake.files[path]
            fake.worker.poll = lambda: 5
            fake.files["/tmp/aha3d-kit.log"] = b"Kit failed on startup"
        elif failure in {"receipt", "revision", "smoke"}:
            receipt = json.loads(fake.files[path])
            if failure == "receipt":
                receipt["scene"] = "/untrusted/scene.usda"
            elif failure == "revision":
                receipt["revision"] = "r999"
            else:
                receipt["reprojection_errors_px"]["7"]["red"] = 4
            fake.files[path] = json.dumps(receipt).encode()
        elif failure == "missing":
            del fake.files[f"{directory}/view_2.png"]
        else:
            path = f"{directory}/view_2.png"
            fake.files[path] = b"X" + fake.files[path][1:]

    fake.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="Modal Isaac"):
            if failure == "smoke":
                renderer.smoke(tmp_path)
            else:
                renderer.evaluate(smoke.smoke_request(), tmp_path)
        with pytest.raises(RuntimeError, match="prior render failure"):
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "/untrusted/scene.usda" not in fake.reads
    assert not (tmp_path / "scene.usda").exists()
    if failure == "worker":
        assert (tmp_path / "kit.log").read_bytes() == b"Kit failed on startup"
    assert fake.events[-2:] == ["sandbox terminated", "app exited"]


@pytest.mark.parametrize("artifact", ["scene.usda", "view_7.png", "view_2.png", "scene_edited.usda"])
def test_modal_rejects_truncated_transfer_even_with_valid_header(fake, tmp_path, artifact):
    def render(job, directory):
        fake.render_artifacts(job, directory)
        path = f"{directory}/{artifact}"
        fake.files[path] = fake.files[path][:len(fake.files[path]) // 2]

    fake.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match=rf"Incomplete Modal Isaac artifact transfer: {artifact}"):
            if artifact == "scene_edited.usda":
                renderer.smoke(tmp_path)
            else:
                renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sizes", [None, {"scene.usda": 20}, {"scene.usda": True, "view_7.png": 1, "view_2.png": 1}])
def test_modal_rejects_missing_or_invalid_artifact_byte_counts(fake, tmp_path, sizes):
    def render(job, directory):
        fake.render_artifacts(job, directory)
        path = f"{directory}/kit_receipt.json"
        receipt = json.loads(fake.files[path])
        del receipt["artifact_bytes"]
        if sizes is not None:
            receipt["artifact_bytes"] = sizes
        fake.files[path] = json.dumps(receipt).encode()

    fake.render = render
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="valid artifact byte counts"):
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert not list(tmp_path.iterdir())
    assert not any(path.endswith((".usda", ".png")) for path in fake.reads)


def test_modal_worker_exit_without_kit_log_uses_safe_fallback(fake, tmp_path):
    fake.render = lambda *_: None
    fake.worker.poll = lambda: 5
    read_bytes = fake.fs.read_bytes

    def read(remote):
        if remote == modal_worker._LOG:
            raise RuntimeError("credential in raw SDK exception")
        return read_bytes(remote)

    fake.fs.read_bytes = read
    with modal_runner.ModalRenderer(minutes=1) as renderer:
        with pytest.raises(RuntimeError, match="exited with status 5.*No Kit log was available") as exc:
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "credential" not in str(exc.value)
    assert not list(tmp_path.iterdir())


def test_modal_app_exit_does_not_report_host_or_cleanup_errors(fake, tmp_path):
    fake.box.terminate = Mock(side_effect=RuntimeError("private SDK detail"))
    with pytest.raises(ValueError, match="private host detail"), modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
        raise ValueError("private host detail")
    fake.box.terminate.assert_called_once_with(wait=True)
    assert fake.events[-1] == "app exited"
    assert fake.app_exception is None


@pytest.mark.parametrize("failure", [RuntimeError("raw SDK detail"), KeyboardInterrupt()])
def test_modal_terminates_after_setup_failure_or_interruption(fake, tmp_path, failure):
    fake.fs.copy_from_local = Mock(side_effect=failure)
    with pytest.raises(type(failure)) as error, modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert "raw SDK detail" not in str(error.value)
    assert fake.events == ["app entered", "sandbox terminated", "app exited"]
    fake.sdk.Sandbox.create.assert_called_once()


@pytest.mark.parametrize("when", ["idle", "render"])
def test_modal_total_deadline_covers_render_polling_and_host_wait(fake, tmp_path, monkeypatch, when):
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
            fake.render = lambda *_: None
            renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert len(fake.jobs) == 1
    fake.sdk.Sandbox.create.assert_called_once()
    assert fake.events[-2:] == ["sandbox terminated", "app exited"]


def test_modal_does_not_overwrite_artifacts(fake, tmp_path):
    existing = tmp_path / "scene.usda"
    existing.write_bytes(b"preserve")
    with pytest.raises(FileExistsError), modal_runner.ModalRenderer(minutes=1) as renderer:
        renderer.evaluate(smoke.smoke_request(), tmp_path)
    assert existing.read_bytes() == b"preserve"
    assert fake.events == []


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
