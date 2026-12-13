"""Offline checks for the optional Modal tool. No SDK or GPU is required."""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

FILES = (
    "src/aha3d/__init__.py", "src/aha3d/isaac/__init__.py", "src/aha3d/isaac/scene.py",
    "src/aha3d/isaac/runner.py", "src/aha3d/isaac/kit.py", "src/aha3d/isaac/smoke.py",
)
LAUNCH = ["--launch-once", "--eula-already-accepted"]
PASS = "".join(
    f"View {slot} {color}: observed [30 20], expected [30 20], error 0.01 px\n"
    for slot in (7, 2) for color in ("red", "blue")
) + "Kit smoke passed: /tmp/synthetic/results\n"


def git(root, *args):
    return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                    "-c", "commit.gpgsign=false", *args], cwd=root, text=True).strip()


@pytest.fixture
def tool(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/isaac"))
    import modal_smoke

    monkeypatch.setattr(modal_smoke, "ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "modal", None)
    git(tmp_path, "init", "-q")
    for name in (*FILES, "src/aha3d/private.py", "room.png"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# committed {name}")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "Synthetic checkout")
    return modal_smoke


def test_only_regular_git_blobs_from_current_head(tool):
    root = tool.ROOT
    (root / FILES[0]).write_text("dirty")
    link = root / FILES[1]
    link.unlink()
    link.symlink_to(root / "room.png")
    revision, data = tool.payload()
    assert revision == git(root, "rev-parse", "HEAD")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert archive.getnames() == list(FILES)
        for name in FILES:
            assert archive.extractfile(name).read().decode() == f"# committed {name}"
    git(root, "commit", "-qam", "Replace module with a symlink")
    with pytest.raises(ValueError, match="regular file"):
        tool.payload()


def test_committed_smoke_archive_runs_packaged_entrypoint(tool, tmp_path):
    pytest.importorskip("pxr.Usd")
    source = Path(__file__).resolve().parents[1]
    for name in FILES:
        (tool.ROOT / name).write_bytes((source / name).read_bytes())
    git(tool.ROOT, "commit", "-qam", "Synthetic checkout with actual smoke sources")
    _, data = tool.payload()

    image = tmp_path / "isaac-sim"
    image.mkdir()
    python = image / "python.sh"
    python.write_text('#!/bin/sh\nunset ACCEPT_EULA OMNI_KIT_ACCEPT_EULA\nexport PYTHONPATH="$PYTHONPATH:$PWD"\n'
                      f'exec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o700)
    (image / "isaacsim.py").write_text('''
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
from pxr import Usd

from aha3d.isaac import kit
from aha3d.isaac.smoke import _MARKERS, _VIEW_OFFSETS


def draw_markers(app, stage, true_path, view, output):
    image = Image.new("RGB", (view["width"], view["height"]))
    draw = ImageDraw.Draw(image)
    (fx, _, cx), (_, fy, cy), _ = view["K"]
    for position, color, _, _ in _MARKERS:
        x, y, z = [a - b for a, b in zip(position, _VIEW_OFFSETS[view["slot"]])]
        u, v = round(fx * x / z + cx), round(fy * y / z + cy)
        draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=color)
    image.save(output)


def SimulationApp(config):
    assert config["headless"] and __debug__
    assert Path(kit.__file__).is_relative_to(os.environ["PYTHONPATH"].split(os.pathsep)[0])
    kit._new_stage = Usd.Stage.CreateInMemory
    kit._render_view = draw_markers
    return SimpleNamespace(close=lambda **_: None)
''')
    # Exercise the actual archive extraction and Python command without invoking Modal or Kit.
    result = subprocess.run(["/bin/bash", "-euc", tool.COMMAND[-1]], cwd=image, input=data,
                            env={"PATH": os.defpath, "TMPDIR": str(tmp_path)}, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr.decode()
    errors = tool.evidence(result.returncode, result.stdout.decode())
    assert set(errors) == {"7-red", "7-blue", "2-red", "2-blue"}
    assert all(0 <= error < 1 for error in errors.values())
    (edited,) = tmp_path.glob("*/results/scene_edited.usda")
    assert edited.read_text().startswith("#usda 1.0")


def test_default_is_local_and_launch_requires_consent(tool, capsys):
    tool.main([])
    assert json.loads(capsys.readouterr().out)["dry_run"]
    with pytest.raises(SystemExit) as exc:
        tool.main(["--launch-once"])
    assert exc.value.code == 2 and "license" in capsys.readouterr().err
    assert not (tool.ROOT / ".runtime").exists()


@pytest.mark.parametrize("failure", [None, "submit", "timeout", "missing evidence"])
def test_one_bounded_submission_and_cleanup(tool, monkeypatch, failure, capsys):
    sandbox = Mock(object_id="sb-offline", returncode=0)
    sandbox.stdin.drain.aio = AsyncMock()
    sandbox.wait.aio = AsyncMock(side_effect=TimeoutError("secret") if failure == "timeout" else None)
    output = "" if failure == "missing evidence" else PASS
    sandbox.stdout.read.aio = AsyncMock(return_value="secret\n" + output)
    sandbox.terminate.aio = AsyncMock()
    app, image = Mock(), Mock()
    app.run.aio.return_value = nullcontext()
    image.build.aio = AsyncMock()
    sdk = SimpleNamespace(__version__="1.7.0", App=Mock(return_value=app), Image=Mock(), Sandbox=Mock())
    sdk.Image.from_registry.return_value = image
    submit = sdk.Sandbox.create.aio = AsyncMock(return_value=sandbox)
    if failure == "submit":
        submit.side_effect = RuntimeError("secret")
    monkeypatch.setitem(sys.modules, "modal", sdk)
    if failure:
        with pytest.raises(SystemExit, match="Smoke failed") as exc:
            tool.main(LAUNCH)
        assert "secret" not in str(exc.value)
    else:
        tool.main(LAUNCH)
    with pytest.raises(SystemExit) as repeated:
        tool.main(LAUNCH)
    assert repeated.value.code == 2
    sdk.App.assert_called_once_with("isaac-smoke", include_source=False)
    assert sdk.Image.from_registry.call_args.kwargs["setup_dockerfile_commands"][0] == "ENTRYPOINT []"
    image.build.aio.assert_awaited_once_with(app)
    submit.assert_awaited_once()
    assert submit.call_args.kwargs == {"app": app, "image": image, **tool.SANDBOX}
    options = submit.call_args.kwargs
    assert options["gpu"] == "L40S" and options["timeout"] == 540 and options["block_network"]
    assert not options["include_oidc_identity_token"] and not {"secrets", "volumes", "env"} & options.keys()
    assert submit.call_args.args[:3] == ("/usr/bin/timeout", "--kill-after=10s", "480s")
    if failure != "submit":
        sandbox.stdin.write.assert_called_once_with(tool.payload()[1])
        sandbox.terminate.aio.assert_awaited_once_with(wait=True)
    record = (tool.ROOT / ".runtime/isaac-modal-smoke.jsonl").read_text()
    assert ('"verified"' in record) == (failure is None)
    captured = capsys.readouterr()
    assert "Existing attempt" in captured.err
    assert "secret" not in captured.out + captured.err + record


@pytest.mark.parametrize(("code", "output"), [
    (1, PASS), (0, PASS + PASS), (0, PASS.replace("7 red", "2 red")), (0, PASS.replace("0.01", "9.50")),
])
def test_incomplete_or_failed_evidence_is_never_success(tool, code, output):
    with pytest.raises(RuntimeError, match="Incomplete"):
        tool.evidence(code, output)
