"""Launch a standalone Isaac Sim worker without importing Kit on the host."""

import json
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

_KIT_STARTUP_SHUTDOWN_SECONDS = 300
_KIT_VIEW_TIMEOUT_SECONDS = 180


def _paths_for_revision(request, directory):
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError(f"Expected an existing absolute revision directory: {directory}")
    slots = [view["slot"] for view in request["views"]]
    if not slots or any(type(slot) is not int or slot < 0 for slot in slots) or len(set(slots)) != len(slots):
        raise ValueError("Render slots must be distinct nonnegative integers, with at least one view")
    return {
        "revision": request["revision"],
        "scene": str(directory / "scene.usda"),
        "renders": [{"slot": slot, "path": str(directory / f"view_{slot}.png")} for slot in slots],
    }


def _output_paths(receipt):
    return [Path(receipt["scene"]), *(Path(render["path"]) for render in receipt["renders"])]


def _require_unused(paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite an Isaac revision artifact: {path}")


def evaluate(request: dict, directory: Path, *, isaac_python: str, gpu: int) -> dict:
    """Author and render one revision in a fresh, already-created directory."""
    expected = _paths_for_revision(request, directory)
    if type(gpu) is not int or gpu < 0:
        raise ValueError("Isaac Sim GPU must be a nonnegative integer")
    request_path = directory / "kit_request.json"
    receipt_path = directory / "kit_receipt.json"
    log_path = directory / "kit.log"
    artifacts = _output_paths(expected)
    _require_unused([request_path, receipt_path, log_path, *artifacts])
    payload = json.dumps(request, allow_nan=False)
    with request_path.open("x", encoding="utf-8") as file:
        file.write(payload)

    command = [isaac_python, "-u", "-m", "aha3d.isaac.kit", str(request_path), str(gpu)]
    timeout = _KIT_STARTUP_SHUTDOWN_SECONDS + _KIT_VIEW_TIMEOUT_SECONDS * len(expected["renders"])
    with log_path.open("xb") as log, TemporaryDirectory(prefix="aha3d-kit-") as imports:
        # A wheel's package parent is the host site-packages, which can include an
        # incompatible pxr or NumPy. Expose just aha3d to the Isaac interpreter.
        Path(imports, "aha3d").symlink_to(Path(__file__).resolve().parents[1], target_is_directory=True)
        env = dict(os.environ, PYTHONPATH=imports, PYTHONSAFEPATH="1", PYTHONNOUSERSITE="1")
        try:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                returncode = child.wait(timeout=timeout)
            except BaseException:
                if child.returncode is None:
                    # Kill the owned group before reaping its leader, including python.sh's children.
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    # A task blocked in the kernel may not exit immediately even after SIGKILL.
                    with suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=5)
                raise
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Isaac Sim timed out for {request['revision']} after {timeout:g}s. See {log_path}") from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Isaac Sim failed for {request['revision']}: {exc}. See {log_path}") from exc

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt != expected:
            raise ValueError("receipt does not match the requested revision and artifact paths")
        for path in artifacts:
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty artifact: {path}")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Invalid Isaac Sim output for {request['revision']}: {exc}. See {log_path}") from exc
    return receipt
