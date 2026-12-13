"""Verify calibrated RTX rendering and editable USD with a synthetic Kit scene."""

import argparse
import sys
from pathlib import Path

from .kit import evaluate_in_kit, start_app
from .runner import _require_unused

_MARKERS = (([-0.86, 0.30, 4.0], "red", [0.85, 0.003, 0.003], 0),
            ([0.85, -0.50, 4.5], "blue", [0.003, 0.003, 0.85], 2))
_VIEW_OFFSETS = {7: [0.0, 0.0, 0.0], 2: [0.35, -0.2, 0.0]}


def smoke_request():
    import numpy as np

    right = np.array([0.8, -0.6, 0.0])
    forward = np.array([0.6, 0.8, 0.0])
    down = np.array([0.0, 0.0, -1.0])
    rotation = np.column_stack((right, 0.96 * down - 0.28 * forward, 0.96 * forward + 0.28 * down))
    origin = np.array([1.3, -3.4, 2.4])
    objects = []
    for position, name, color, _ in _MARKERS:
        objects.append({
            "id": name, "shape": "sphere", "center": (origin + rotation @ position).tolist(),
            "size": [0.54, 0.54, 0.54], "color": color, "roughness": 0.85,
        })
    views = []
    for slot, w, h, fx, fy, cx, cy in [
        (7, 320, 224, 210, 295, 124.25, 91.75),
        (2, 192, 144, 180, 130, 110.75, 58.25),
    ]:
        c2w = np.eye(4)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = origin + rotation @ _VIEW_OFFSETS[slot]
        views.append({"slot": slot, "width": w, "height": h, "c2w": c2w.tolist(),
                      "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]})
    return {
        "revision": "r001", "scene": {"objects": objects,
                                     "lights": [{"id": "fill", "type": "dome", "intensity": 1000}]},
        "views": views,
    }


def _check_renders(receipt, request):
    import numpy as np
    from PIL import Image

    views = request["views"]
    assert receipt["revision"] == request["revision"]
    assert [item["slot"] for item in receipt["renders"]] == [view["slot"] for view in views]
    errors = {}
    for view, render in zip(views, receipt["renders"], strict=True):
        slot = render["slot"]
        with Image.open(render["path"]) as image:
            assert image.mode == "RGB" and image.size == (view["width"], view["height"])
            pixels = np.asarray(image).astype(float)
        (fx, _, cx), (_, fy, cy), _ = view["K"]
        errors[str(slot)] = {}
        for position, name, _, channel in _MARKERS:
            x, y, z = np.asarray(position) - _VIEW_OFFSETS[slot]
            expected = np.array([fx * x / z + cx, fy * y / z + cy])
            dominant = pixels[..., channel]
            other = np.max(np.delete(pixels, channel, axis=2), axis=2)
            rows, cols = np.where((dominant > 30) & (dominant > 1.4 * other))
            assert len(rows) > 30, f"View {slot} has too few {name} marker pixels: {len(rows)}"
            observed = np.array([cols.mean(), rows.mean()])
            error = np.linalg.norm(observed - expected)
            print(f"View {slot} {name}: observed {observed}, expected {expected}, error {error:.2f} px", flush=True)
            assert error < 4, f"View {slot} {name} marker missed its projection by {error:.2f} px"
            errors[str(slot)][name] = float(error)
    return errors


def _check_editable(scene_path, views, edited):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(scene_path))
    assert stage.GetDefaultPrim().GetPath().pathString == "/World"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert not any(prim.GetName().startswith("Aha3dRenderCamera_") for prim in stage.Traverse())
    for view in views:
        slot, width, height = view["slot"], view["width"], view["height"]
        (fx, _, cx), (_, fy, cy), _ = view["K"]
        camera = UsdGeom.Camera.Get(stage, f"/World/Cameras/view_{slot}")
        assert camera
        lens = camera.GetFocalLengthAttr().Get()
        aperture_x = camera.GetHorizontalApertureAttr().Get()
        aperture_y = camera.GetVerticalApertureAttr().Get()
        assert abs(lens / aperture_x * width - fx) < 0.01
        assert abs(lens / aperture_y * height - fy) < 0.01
        # Convert the saved filmback's edge coordinates back to OpenCV pixel centers.
        saved_cx = width / 2 - camera.GetHorizontalApertureOffsetAttr().Get() * width / aperture_x - 0.5
        saved_cy = height / 2 + camera.GetVerticalApertureOffsetAttr().Get() * height / aperture_y - 0.5
        assert abs(saved_cx - cx) < 0.01, f"Saved view {slot} cx: {saved_cx} != {cx}"
        assert abs(saved_cy - cy) < 0.01, f"Saved view {slot} cy: {saved_cy} != {cy}"

    path = "/World/Objects/red"
    old_bytes = scene_path.read_bytes()
    position = Gf.Vec3d(2.0, 3.0, 4.0)
    assert UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(position))
    assert stage.GetRootLayer().Export(str(edited))
    reopened = Usd.Stage.Open(str(edited))
    matrix = UsdGeom.Xformable(reopened.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert matrix.ExtractTranslation() == position
    assert scene_path.read_bytes() == old_bytes


def run_smoke(app, output: Path) -> dict:
    request = smoke_request()
    edited = output / "scene_edited.usda"
    _require_unused([edited])
    receipt = evaluate_in_kit(app, request, output)
    errors = _check_renders(receipt, request)
    _check_editable(Path(receipt["scene"]), request["views"], edited)
    return dict(receipt, status="ok", edited_scene=str(edited), reprojection_errors_px=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}")
    sys.argv[1:] = []
    app = start_app(0)
    try:
        run_smoke(app, output)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    print(f"Kit smoke passed: {output}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
