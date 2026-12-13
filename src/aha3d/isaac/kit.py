"""Author and render one revision inside standalone Isaac Sim 6.2."""

import json
import math
import sys
import time
from pathlib import Path

from .runner import (
    _KIT_VIEW_TIMEOUT_SECONDS,
    _output_paths,
    _paths_for_revision,
    _require_unused,
)


def start_app(gpu: int):
    from isaacsim import SimulationApp

    return SimulationApp({
        "headless": True, "multi_gpu": False, "active_gpu": gpu,
        "enable_crashreporter": False,
    })


def render_projection(view):
    """Return RTX raster, focal length and affine remap for a validated camera."""
    (fx, _, cx), (_, fy, cy), _ = view["K"]
    focal = max(fx, fy)
    sx, sy = focal / fx, focal / fy
    # Center an isotropic lens on the original optical axis. Keep the requested field
    # of view and enough overscan for bicubic sampling, without undersampling either axis.
    half_w = max(abs(-0.5 - cx), abs(view["width"] - 0.5 - cx)) * sx + 2
    half_h = max(abs(-0.5 - cy), abs(view["height"] - 0.5 - cy)) * sy + 2
    if max(half_w, half_h) > 8192:
        raise ValueError(f"View {view['slot']} requires calibrated overscan larger than 16384 pixels")
    width, height = 2 * math.ceil(half_w), 2 * math.ceil(half_h)
    # OpenCV K uses integer-indexed pixel centers; Pillow's affine uses edge coordinates.
    affine = (sx, 0, width / 2 - sx * (cx + 0.5), 0, sy, height / 2 - sy * (cy + 0.5))
    return (width, height), focal, affine


def _capture_rgb(app, camera_path, size):
    import omni.replicator.core as rep
    from PIL import Image

    rgb = rep.annotators.get("rgb")
    product = rep.create.render_product(camera_path, size)
    try:
        rgb.attach(product)
        try:
            # Kit can report a ready stage before RTX has a valid render product.
            deadline = time.monotonic() + _KIT_VIEW_TIMEOUT_SECONDS
            frames = 0
            while frames < 6:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"RTX did not produce RGB frames for {camera_path} in time")
                app.update()
                rep.orchestrator.step(delta_time=0.0, rt_subframes=16, wait_for_render=True)
                pixels = rgb.get_data()
                if pixels is None or not pixels.size:
                    continue
                if (pixels.ndim != 3 or pixels.shape[:2] != size[::-1]
                        or pixels.shape[2] not in (3, 4) or pixels.dtype.name != "uint8"):
                    raise RuntimeError(f"Expected {size} uint8 RGB(A) from {camera_path}, "
                                       f"got {pixels.shape} {pixels.dtype}")
                frames += 1
            return Image.fromarray(pixels).convert("RGB")
        finally:
            rgb.detach()
    finally:
        product.destroy()


def _render_view(app, stage, true_path, view, output):
    from PIL import Image
    from pxr import Usd, UsdGeom

    size, focal, affine = render_projection(view)
    original = UsdGeom.Camera.Get(stage, true_path)
    path = f"/Aha3dRenderCamera_{view['slot']}"
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        camera = UsdGeom.Camera.Define(stage, path)
        camera.MakeMatrixXform().Set(original.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        camera.CreateClippingRangeAttr(original.GetClippingRangeAttr().Get())
        camera.CreateFocalLengthAttr(50.0)
        camera.CreateHorizontalApertureAttr(50.0 * size[0] / focal)
        camera.CreateVerticalApertureAttr(50.0 * size[1] / focal)
    try:
        print(f"Rendering view {view['slot']} via {size[0]} x {size[1]} RTX raster", flush=True)
        image = _capture_rgb(app, path, size)
        image = image.transform((view["width"], view["height"]), Image.Transform.AFFINE,
                                affine, resample=Image.Resampling.BICUBIC)
        with Path(output).open("xb") as file:
            image.save(file, format="PNG")
    finally:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.RemovePrim(path)


def _new_stage():
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd

    context = omni.usd.get_context()
    created = context.new_stage()
    stage = context.get_stage()
    if created is False or stage is None:
        raise RuntimeError("Isaac Sim could not create a new live USD stage")
    rep.orchestrator.set_capture_on_play(False)
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    timeline.set_current_time(0.0)
    timeline.commit()
    return stage


def evaluate_in_kit(app, request: dict, directory: Path) -> dict:
    """Author on a new live Kit stage and return evidence from its calibrated views."""
    from .scene import author

    receipt = _paths_for_revision(request, directory)
    _require_unused(_output_paths(receipt))
    stage = _new_stage()
    root = stage.GetRootLayer()
    # Discard Kit's new-stage template before authoring; never open or edit an input USD.
    root.Clear()
    stage.SetEditTarget(root)
    camera_paths = author(stage, request["scene"], request["views"])
    if not root.Export(receipt["scene"]):
        raise RuntimeError(f"Could not save authored scene: {receipt['scene']}")

    for view, render in zip(request["views"], receipt["renders"], strict=True):
        _render_view(app, stage, camera_paths[view["slot"]], view, render["path"])
    return receipt


def _main():
    request_file, gpu = sys.argv[1:]
    sys.argv[1:] = []  # SimulationApp forwards command-line options to Kit.
    request_path = Path(request_file)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    app = start_app(int(gpu))
    try:
        receipt = evaluate_in_kit(app, request, request_path.parent)
        with (request_path.parent / "kit_receipt.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, allow_nan=False)
    except BaseException:
        # Kit's fast shutdown may terminate the interpreter instead of returning.
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    _main()
