"""Shared fake Modal SDK for the renderer and CLI tests."""

import io
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from aha3d.isaac import smoke
from aha3d.isaac.runner import _output_paths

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
        self.client = SimpleNamespace(hello=Mock())
        self.sdk = SimpleNamespace(
            __version__="1.7.0", App=Mock(return_value=SimpleNamespace(run=self.app)),
            Client=SimpleNamespace(from_env=Mock(return_value=self.client)),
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
        # Distinguish revisions in the controller's evidence comparisons.
        color = (len(self.jobs) * 5, 40, 100)
        for view, render in zip(request["views"], receipt["renders"], strict=True):
            output = io.BytesIO()
            Image.new("RGB", (view["width"], view["height"]), color).save(output, format="PNG")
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
def fake_modal(monkeypatch):
    """Keep the real ModalRenderer and replace only its SDK transport."""
    runtime = FakeModal()
    monkeypatch.setitem(sys.modules, "modal", runtime.sdk)
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    return runtime
