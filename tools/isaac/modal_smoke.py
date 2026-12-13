"""Run one manual, synthetic Isaac Sim 6.2 smoke on Modal.

Run `python tools/isaac/modal_smoke.py` for a local manifest. Review that
commit's six files first. Only their committed contents go to the sandbox.
For a paid run, install modal==1.7.0 in a separate host environment and
authenticate locally. After accepting NVIDIA's license and approving the
cost, add `--launch-once --eula-already-accepted` to the command.

One L40S sandbox has a maximum lifetime of 540 seconds. CPU, memory and
image preparation may incur additional charges. The local attempt record
.runtime/isaac-modal-smoke.jsonl blocks another submission in this checkout.
If interrupted, check the Modal dashboard before considering a new test.
"""

import argparse
import asyncio
import io
import json
import os
import re
import subprocess
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "src/aha3d/__init__.py",
    "src/aha3d/isaac/__init__.py",
    "src/aha3d/isaac/scene.py",
    "src/aha3d/isaac/runner.py",
    "src/aha3d/isaac/kit.py",
    "src/aha3d/isaac/smoke.py",
)
IMAGE = "nvcr.io/nvidia/isaac-sim:6.2.0"
SETUP = [
    "ENTRYPOINT []",
    "ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics",
    # Check the image on CPU before requesting a GPU.
    ("RUN test -x /usr/bin/timeout && test -x /usr/bin/setpriv && test -x /usr/bin/tar "
     "&& test -x /bin/bash && test -x /isaac-sim/python.sh && getent passwd 1234 >/dev/null"),
]
SANDBOX = {
    "gpu": "L40S", "runtime": "gvisor", "timeout": 540, "workdir": "/isaac-sim",
    "cpu": (4, 8), "memory": (32768, 49152), "block_network": True, "include_oidc_identity_token": False,
}
# Modal ignores the registry USER. Run Kit as the image's Isaac Sim account.
# An orphaned container receives no archive and exits without launching Kit.
COMMAND = (
    "/usr/bin/timeout", "--kill-after=10s", "480s",
    "/usr/bin/setpriv", "--reuid=1234", "--regid=1234", "--init-groups", "--no-new-privs",
    "/bin/bash", "-euc", """
umask 077
stage=$(mktemp -d)
timeout 30s tar -xf - --no-same-owner -C "$stage"
export HOME=/isaac-sim PYTHONPATH="$stage/src" PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONOPTIMIZE=0 ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
unset PRIVACY_CONSENT PRIVACY_USERID
exec ./python.sh -u -m aha3d.isaac.smoke "$stage/results" </dev/null
""",
)


def payload():
    """Package one immutable Git tree without following worktree files or symlinks."""
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "--git-dir=.git", *args],
                                       cwd=ROOT, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})

    revision = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    rows = git("ls-tree", revision, "--", *FILES).decode().splitlines()
    blobs = {name: oid for mode, _, oid, name in map(str.split, rows) if mode in {"100644", "100755"}}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name in FILES:
            if name not in blobs:
                raise ValueError(f"Expected a regular file at {revision}:{name}")
            source = git("cat-file", "blob", blobs[name])
            member = tarfile.TarInfo(name)
            member.size = len(source)
            archive.addfile(member, io.BytesIO(source))
    if buf.tell() > 2 * 1024 * 1024:
        raise ValueError("Source archive exceeds the Modal stdin buffer")
    return revision, buf.getvalue()


def evidence(code, output):
    """Kit can terminate the interpreter early. Require both views and the post-edit success line."""
    results = re.findall(r"^View ([72]) (red|blue): observed .* error ([0-9]+\.[0-9]{2}) px$", output, re.MULTILINE)
    expected = {("7", "red"), ("7", "blue"), ("2", "red"), ("2", "blue")}
    if (code != 0 or len(results) != 4 or {(slot, color) for slot, color, _ in results} != expected
            or any(float(err) > 4 for _, _, err in results)
            or len(re.findall(r"^Kit smoke passed: /.+/results$", output, re.MULTILINE)) != 1):
        raise RuntimeError(f"Incomplete Isaac smoke, status {code}")
    return {f"{slot}-{color}": float(error) for slot, color, error in results}


@contextmanager
def redact_errors():
    # The SDK reports exceptions to Modal on app exit. Never forward raw
    # credentials, paths or log output in diagnostics or local receipts.
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - redact even unexpected third-party errors
        raise SystemExit(f"Smoke failed ({type(exc).__name__}). Check the Modal dashboard and local receipt.") from None


async def launch(modal, revision, data, receipt):
    app = modal.App("isaac-smoke", include_source=False)
    image = modal.Image.from_registry(IMAGE, platform="linux/amd64", setup_dockerfile_commands=SETUP)
    async with app.run.aio():
        with redact_errors():
            await image.build.aio(app)
        with redact_errors(), receipt.open("x", encoding="utf-8") as record:
            start = time.monotonic()

            def note(event, **fields):
                row = {"event": event, "elapsed_s": round(time.monotonic() - start, 3), **fields}
                print(json.dumps(row), file=record, flush=True)

            # Reserve before submission. Ambiguous failures must never trigger a replacement.
            note("reserved", revision=revision, gpu=SANDBOX["gpu"], timeout=SANDBOX["timeout"])
            sandbox = None
            try:
                async with asyncio.timeout(520):
                    sandbox = await modal.Sandbox.create.aio(*COMMAND, app=app, image=image, **SANDBOX)
                    note("created", sandbox=sandbox.object_id)
                    print(f"Sandbox {sandbox.object_id}", flush=True)
                    sandbox.stdin.write(data)
                    sandbox.stdin.write_eof()
                    await sandbox.stdin.drain.aio()
                    stdout, _ = await asyncio.gather(sandbox.stdout.read.aio(), sandbox.wait.aio())
                    note("exit", code=sandbox.returncode)
                    errors = evidence(sandbox.returncode, stdout)
            finally:
                if sandbox is not None:
                    async with asyncio.timeout(20):
                        await sandbox.terminate.aio(wait=True)
                    note("stopped")
            note("verified", marker_errors_px=errors)
            return errors
    raise RuntimeError("The ephemeral application stopped without a verified result")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--launch-once", action="store_true", help="Request one billable L40S sandbox")
    parser.add_argument("--eula-already-accepted", action="store_true", help="Confirm prior NVIDIA license acceptance")
    args = parser.parse_args(argv)
    if args.launch_once and not args.eula_already_accepted:
        parser.error("Launch requires prior NVIDIA license acceptance")
    revision, data = payload()
    print(json.dumps({"revision": revision, "image": IMAGE, "sandbox": SANDBOX, "files": FILES,
                      "bytes": len(data), "dry_run": not args.launch_once}), flush=True)
    if not args.launch_once:
        return

    receipt = ROOT / ".runtime" / "isaac-modal-smoke.jsonl"
    if receipt.parent.is_symlink() or receipt.exists() or receipt.is_symlink():
        parser.error(f"Existing attempt or unsafe receipt path at {receipt}")
    receipt.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        import modal
    except ImportError:
        parser.error("Install modal==1.7.0 in the host environment")
    if modal.__version__ != "1.7.0":
        parser.error("Install modal==1.7.0 in the host environment")
    with redact_errors():
        errors = asyncio.run(launch(modal, revision, data, receipt))
    print("Verified marker errors in pixels", errors)


if __name__ == "__main__":
    main()
