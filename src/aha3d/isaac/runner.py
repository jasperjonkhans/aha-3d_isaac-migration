"""Launch a standalone Isaac Sim worker without importing Kit on the host."""

import json
import os
import subprocess
from pathlib import Path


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

    env = os.environ.copy()
    source = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    command = [isaac_python, "-u", "-m", "aha3d.isaac.kit", str(request_path), str(gpu)]
    with log_path.open("xb") as log:
        try:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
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
