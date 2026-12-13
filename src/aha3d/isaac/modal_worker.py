"""Serve sequential render jobs on the main thread of one headless Kit app."""

import json
import time
import traceback
from itertools import count
from pathlib import Path, PurePosixPath

from .kit import evaluate_in_kit, start_app
from .runner import _output_paths
from .smoke import run_smoke

_REQUEST = "/tmp/aha3d-request-{}.json"
_RESULTS = PurePosixPath("/tmp/aha3d-results")
_LOG = "/tmp/aha3d-kit.log"
_RECEIPT = "kit_receipt.json"


def _serve(app):
    results = Path(_RESULTS)
    results.mkdir(mode=0o700)
    for number in count(1):
        request_path = Path(_REQUEST.format(number))
        while not request_path.is_file():
            time.sleep(0.1)
        request = json.loads(request_path.read_text(encoding="utf-8"))
        directory = results / str(number)
        directory.mkdir()
        receipt = (run_smoke(app, directory) if request is None
                   else evaluate_in_kit(app, request, directory))
        # Capture final lengths so the host can reject incomplete downloads.
        paths = _output_paths(receipt)
        if request is None:
            paths.append(Path(receipt["edited_scene"]))
        receipt["artifact_bytes"] = {path.name: path.stat().st_size for path in paths}
        pending = directory / "receipt.pending"
        pending.write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
        pending.rename(directory / _RECEIPT)


def main():
    app = start_app(0)
    try:
        _serve(app)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise


if __name__ == "__main__":
    main()
