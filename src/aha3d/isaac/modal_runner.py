"""Render declarative Isaac scenes in one bounded, optional Modal Sandbox."""

import json
import os
import re
import time
from contextlib import ExitStack, suppress
from pathlib import Path

from .kit import render_projection
from .modal_worker import _LOG, _RECEIPT, _REQUEST, _RESULTS
from .runner import _output_paths, _paths_for_revision, _require_unused
from .scene import _parse_records, _record
from .smoke import _MARKERS, smoke_request

ISAAC_IMAGE = "nvcr.io/nvidia/isaac-sim:6.2.0"
GPU = "L40S"
_MODAL_VERSION = "1.7.0"
_KIT_WORKDIR = "/isaac-sim"
_IMPORTS = "/tmp/aha3d-isaac-src"
_KIT_FILES = ("kit.py", "modal_worker.py", "runner.py", "scene.py", "smoke.py")
_PNG = b"\x89PNG\r\n\x1a\n"


class _RenderError(RuntimeError):
    pass


class ModalRenderer:
    """One lazy sandbox and warm Kit process, shared by a run's sequential renders."""

    def __init__(self, *, minutes: int):
        self._minutes = minutes
        self._session = None
        self._modal = None
        self._box = None
        self._number = 0
        self._failed = False

    def __enter__(self):
        if self._modal is not None:
            raise RuntimeError("A ModalRenderer can only be used for one run")
        if type(self._minutes) is not int or not 1 <= self._minutes <= 10:
            raise ValueError("Modal minutes must be an integer from 1 to 10")
        if os.environ.get("ACCEPT_EULA") != "Y":
            raise ValueError("Review the NVIDIA Isaac Sim license, then set ACCEPT_EULA=Y to use Modal")
        install = "Install the pinned Modal SDK with `pip install 'aha3d[modal]'`"
        try:
            import modal
        except ImportError:
            raise RuntimeError(install) from None
        if getattr(modal, "__version__", None) != _MODAL_VERSION:
            raise RuntimeError(install)
        self._modal = modal
        self._session = ExitStack()
        return self

    def __exit__(self, *exc):
        session, self._session = self._session, None
        try:
            session.__exit__(*exc)
        except Exception:
            if exc[0] is None:
                raise RuntimeError("Could not confirm Modal cleanup; the hard Sandbox time limit still applies") from None

    def _terminate(self):
        if self._box is not None:
            with suppress(self._modal.exception.SandboxTimeoutError):
                self._box.terminate(wait=True)

    def _start(self):
        modal = self._modal
        image = modal.Image.from_registry(ISAAC_IMAGE, setup_dockerfile_commands=[
            "ENTRYPOINT []", "ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
        ])
        app_run = modal.App("aha3d-isaac", include_source=False).run()
        app = app_run.__enter__()
        # Modal reports exceptions passed to the app context on exit. Host errors stay local.
        self._session.callback(app_run.__exit__, None, None, None)
        self._session.callback(self._terminate)
        seconds = self._minutes * 60
        self._box = modal.Sandbox.create(
            "sleep", "infinity", app=app, image=image, gpu=GPU, timeout=seconds,
            cpu=8, memory=32768, workdir=_KIT_WORKDIR, env={"ACCEPT_EULA": "Y"},
            block_network=True, include_oidc_identity_token=False,
        )
        self._deadline = time.monotonic() + seconds
        self._fs = self._box.filesystem
        source_dir = Path(__file__).resolve().parent
        for name in _KIT_FILES:
            self._check_deadline()
            source = source_dir / name
            if source.is_symlink() or not source.is_file():
                raise _RenderError(f"Missing regular Isaac worker source {name}; reinstall AHA-3D")
            self._fs.copy_from_local(source, f"{_IMPORTS}/aha3d/isaac/{name}")
        self._check_deadline()
        # The root-side filesystem helper need not preserve readable modes for Kit's user.
        if self._box.exec("chmod", "-R", "u=rwX,go=rX", _IMPORTS).wait() != 0:
            raise _RenderError("Could not make the Modal Isaac worker source readable by Kit")
        self._check_deadline()
        # Isaac's python.sh adds Kit's paths to this isolated package projection.
        self._worker = self._box.exec(
            "runuser", "-u", "isaac-sim", "--", "env", "-u", "PRIVACY_CONSENT", "-u", "PRIVACY_USERID",
            f"PYTHONPATH={_IMPORTS}", "PYTHONSAFEPATH=1", "PYTHONNOUSERSITE=1", "PYTHONOPTIMIZE=0",
            "/bin/sh", "-c", f"umask 077; exec ./python.sh -u -m aha3d.isaac.modal_worker </dev/null > {_LOG} 2>&1",
            workdir=_KIT_WORKDIR,
        )

    def _timeout(self):
        return TimeoutError(f"Modal Isaac render exceeded the shared {self._minutes}-minute Sandbox limit")

    def _check_deadline(self):
        if self._box is not None and time.monotonic() >= self._deadline:
            raise self._timeout() from None

    def _wait_for_receipt(self, directory):
        while True:
            self._check_deadline()
            try:
                return json.loads(self._fs.read_bytes(str(directory / _RECEIPT)))
            except self._modal.exception.SandboxFilesystemNotFoundError:
                if (code := self._worker.poll()) is not None:
                    raise _RenderError(f"Modal Isaac Kit worker exited with status {code} before completing the render")
                time.sleep(1)
            except ValueError:
                raise _RenderError("Modal Isaac returned an invalid Kit receipt") from None

    def evaluate(self, request: dict, directory: Path) -> dict:
        """Author and render one validated revision into an existing local directory."""
        request = _record(request, "request", ("revision", "scene", "views"))
        if not isinstance(request["revision"], str) or not re.fullmatch(r"r[0-9]{3,}", request["revision"]):
            raise ValueError("Expected an Isaac revision name such as r001")
        _parse_records(request["scene"], request["views"])
        for view in request["views"]:
            render_projection(view)
        return self._render(request, directory, smoke=False)

    def smoke(self, directory: Path) -> dict:
        """Run the packaged Kit smoke checks through the same GPU transport."""
        return self._render(smoke_request(), directory, smoke=True)

    def _render(self, request, directory, *, smoke):
        if self._session is None or self._failed:
            raise RuntimeError("Use a live ModalRenderer context with no prior render failure")
        local = _paths_for_revision(request, directory)
        paths = _output_paths(local)
        if smoke:
            paths.append(directory / "scene_edited.usda")
        _require_unused(paths)
        payload = json.dumps(None if smoke else request, allow_nan=False, separators=(",", ":"))
        self._failed = True  # Never reuse a possibly broken worker or reallocate on failure.
        try:
            if self._box is None:
                self._start()
            self._check_deadline()
            self._number += 1
            remote = _RESULTS / str(self._number)
            request_path = _REQUEST.format(self._number)
            pending = request_path + ".pending"
            self._fs.write_text(payload, pending)
            self._check_deadline()
            # Give only Kit's user access to the completed request before publishing it atomically.
            if self._box.exec(
                "/bin/sh", "-ec", 'chown -- isaac-sim "$1"; chmod 0600 -- "$1"; exec mv -- "$1" "$2"',
                "sh", pending, request_path,
            ).wait() != 0:
                raise _RenderError("Could not publish the Modal Isaac render request")
            receipt = self._wait_for_receipt(remote)
            expected = dict(local, scene=str(remote / paths[0].name), renders=[
                dict(render, path=str(remote / Path(render["path"]).name)) for render in local["renders"]
            ])
            if smoke:
                errors = _smoke_errors(receipt, request)
                expected.update(status="ok", edited_scene=str(remote / paths[-1].name),
                                reprojection_errors_px=errors)
                local.update(status="ok", edited_scene=str(paths[-1]), reprojection_errors_px=errors)
            sizes = receipt.pop("artifact_bytes", None) if isinstance(receipt, dict) else None
            if receipt != expected or any(type(render["slot"]) is not int for render in receipt["renders"]):
                raise _RenderError("Modal Isaac receipt did not match the requested revision and artifacts")
            if (not isinstance(sizes, dict) or set(sizes) != {path.name for path in paths}
                    or any(type(size) is not int or size <= 0 for size in sizes.values())):
                raise _RenderError("Modal Isaac receipt did not include valid artifact byte counts")
            artifacts = []
            for path in paths:
                self._check_deadline()
                try:
                    data = self._fs.read_bytes(str(remote / path.name))
                except self._modal.exception.SandboxFilesystemNotFoundError:
                    raise _RenderError(f"Missing Modal Isaac artifact: {path.name}") from None
                if len(data) != sizes[path.name]:
                    raise _RenderError(f"Incomplete Modal Isaac artifact transfer: {path.name}")
                if not data.startswith(_PNG if path.suffix == ".png" else b"#usda 1.0"):
                    raise _RenderError(f"Invalid Modal Isaac artifact: {path.name}")
                artifacts.append(data)
            self._check_deadline()
        except self._modal.exception.SandboxTimeoutError:
            raise self._timeout() from None
        except Exception as exc:
            self._check_deadline()
            message = (str(exc) if isinstance(exc, _RenderError) else
                       "Modal Isaac render failed; check Modal authentication, Sandbox availability, and Isaac Kit startup")
            # Keep raw SDK errors out of the CLI; retain Kit's diagnostics locally if available.
            if self._box is not None:
                hint = ". No Kit log was available"
                with suppress(Exception):
                    log = self._fs.read_bytes(_LOG)
                    if log:
                        log_path = directory / "kit.log"
                        with log_path.open("xb") as file:
                            file.write(log)
                        hint = f". See {log_path}"
                message += hint
            raise RuntimeError(message) from None

        for path, data in zip(paths, artifacts, strict=True):
            with path.open("xb") as file:
                file.write(data)
        self._failed = False
        return local


def _smoke_errors(receipt, request):
    errors = receipt.get("reprojection_errors_px") if isinstance(receipt, dict) else None
    if (not isinstance(errors, dict) or set(errors) != {str(view["slot"]) for view in request["views"]}
            or any(not isinstance(row, dict) or set(row) != {marker[1] for marker in _MARKERS}
                   or any(type(error) not in (int, float) or not 0 <= error < 4 for error in row.values())
                   for row in errors.values())):
        raise _RenderError("Modal Isaac smoke failed to return valid marker reprojection errors")
    return errors
