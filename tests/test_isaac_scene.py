import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aha3d.isaac.scene import author, validate_view


@pytest.fixture
def scene():
    pytest.importorskip("pxr")
    return {
        "objects": [
            {"id": "crate", "shape": "box", "center": [1, 2, 3], "size": [2, 4, 6], "rotation": [0, 0, 90],
             "color": [0.1, 0.3, 0.7], "roughness": 0.25, "metallic": 0.8},
            {"id": "ball", "shape": "sphere", "center": [0, 0, 2], "size": [1, 2, 1]},
            {"id": "post", "shape": "cylinder", "center": [0, 1, 1], "size": [1, 1, 2]},
            {"id": "panel", "shape": "mesh", "center": [0, 0, 1], "size": [2, 3, 4],
             "vertices": [[-0.5, 0, 0], [0.5, 0, 0], [0.5, 0.25, 0], [-0.5, 0.25, 0], [0, 0, 0.5]],
             "faces": [[0, 1, 2, 3], [0, 4, 1]]},
        ],
        "lights": [
            {"id": "sky", "type": "dome", "intensity": 0.25},
            {"id": "lamp", "type": "sphere", "intensity": 150, "center": [1, 2, 4],
             "color": [1, 0.5, 0.25], "radius": 0.2},
            {"id": "softbox", "type": "rect", "intensity": 250, "center": [2, 3, 4],
             "rotation": [90, 0, 0], "width": 2},
        ],
    }


@pytest.fixture
def view():
    return {"slot": 7, "width": 713, "height": 485, "K": [[540, 0, 296], [0, 460, 247], [0, 0, 1]],
            "c2w": [[0.6, 0, 0.8, 4], [0.8, 0, -0.6, -2], [0, 1, 0, 3], [0, 0, 0, 1]]}


def test_validate_view_on_host_without_usd(view):
    # Ignore site packages and PYTHONPATH even when the test environment includes usd-core.
    probe = """
import json
import sys
from aha3d.isaac.scene import validate_view
validate_view(json.load(sys.stdin))
assert "pxr" not in sys.modules
"""
    subprocess.run([sys.executable, "-ES", "-c", probe], cwd=Path(__file__).resolve().parents[1] / "src",
                   input=json.dumps(view), text=True, check=True)


@pytest.mark.parametrize(("field", "row", "col", "error"), [
    ("K", 0, 1, "skew"),
    ("K", 1, 0, "skew"),
    ("K", 2, 0, "last row"),
    ("c2w", 3, 0, "affine"),
])
def test_validate_view_rejects_small_unsupported_terms_on_host(view, field, row, col, error):
    view[field][row][col] = 1e-9
    with pytest.raises(ValueError, match=f"slot 7.*{error}"):
        validate_view(view, label="slot 7")


def test_author_reopens_self_contained_scene_with_editable_usd_schemas(tmp_path, scene, view):
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

    path = str(tmp_path / "scene.usda")
    stage = Usd.Stage.CreateNew(path)
    unchanged = copy.deepcopy(scene)
    paths = author(stage, scene, [view, dict(view, slot=2)])
    assert scene == unchanged
    assert paths == {7: "/World/Cameras/view_7", 2: "/World/Cameras/view_2"}
    assert stage.GetRootLayer().Save()
    del stage

    stage = Usd.Stage.Open(path)
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert [layer.realPath for layer in stage.GetUsedLayers() if not layer.anonymous] == [path]

    crate = UsdGeom.Cube.Get(stage, "/World/Objects/crate")
    assert crate.GetSizeAttr().Get() == 1
    matrix = crate.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(matrix.Transform(Gf.Vec3d(0.5, 0.5, 0.5))) == pytest.approx((-1, 3, 6))
    ball = UsdGeom.Sphere.Get(stage, "/World/Objects/ball")
    assert ball.GetRadiusAttr().Get() == 0.5
    post = UsdGeom.Cylinder.Get(stage, "/World/Objects/post")
    assert (post.GetRadiusAttr().Get(), post.GetHeightAttr().Get(), post.GetAxisAttr().Get()) == (0.5, 1, "Z")
    panel = UsdGeom.Mesh.Get(stage, "/World/Objects/panel")
    assert panel.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
    assert list(panel.GetFaceVertexCountsAttr().Get()) == [4, 3]
    assert list(panel.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2, 3, 0, 4, 1]
    assert tuple(panel.GetExtentAttr().Get()[1]) == pytest.approx((0.5, 0.25, 0.5))
    matrix = panel.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(matrix.Transform(Gf.Vec3d(panel.GetPointsAttr().Get()[4]))) == pytest.approx((0, 0, 3))

    material, _ = UsdShade.MaterialBindingAPI(crate.GetPrim()).ComputeBoundMaterial()
    assert material.GetPath() == "/World/Looks/crate"
    shader, name, _ = material.ComputeSurfaceSource()
    assert name == "surface"
    assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((0.1, 0.3, 0.7))
    assert shader.GetInput("roughness").Get() == pytest.approx(0.25)
    assert shader.GetInput("metallic").Get() == pytest.approx(0.8)
    ball_material, _ = UsdShade.MaterialBindingAPI(ball.GetPrim()).ComputeBoundMaterial()
    ball_shader, _, _ = ball_material.ComputeSurfaceSource()
    assert tuple(ball_shader.GetInput("diffuseColor").Get()) == pytest.approx((0.5, 0.5, 0.5))

    sky = UsdLux.DomeLight.Get(stage, "/World/Lights/sky")
    assert sky.GetIntensityAttr().Get() == 0.25
    assert not sky.GetTextureFileAttr().HasAuthoredValueOpinion()
    lamp = UsdLux.SphereLight.Get(stage, "/World/Lights/lamp")
    assert lamp.GetIntensityAttr().Get() == 150
    assert lamp.GetRadiusAttr().Get() == pytest.approx(0.2)
    assert tuple(lamp.GetColorAttr().Get()) == pytest.approx((1, 0.5, 0.25))
    softbox = UsdLux.RectLight.Get(stage, "/World/Lights/softbox")
    assert (softbox.GetWidthAttr().Get(), softbox.GetHeightAttr().Get()) == (2, 1)
    matrix = softbox.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(matrix.ExtractTranslation()) == pytest.approx((2, 3, 4))
    assert tuple(matrix.TransformDir(Gf.Vec3d(0, 0, -1))) == pytest.approx((0, 1, 0))
    assert UsdGeom.Camera.Get(stage, paths[7]) and UsdGeom.Camera.Get(stage, paths[2])


def test_author_reopened_asymmetric_camera_projects_opencv_pixel_centers(tmp_path, scene, view):
    from pxr import Gf, Usd, UsdGeom

    path = str(tmp_path / "calibrated.usda")
    stage = Usd.Stage.CreateNew(path)
    paths = author(stage, scene, [view])
    assert stage.GetRootLayer().Save()
    del stage
    stage = Usd.Stage.Open(path)
    frustum = UsdGeom.Camera.Get(stage, paths[7]).GetCamera().frustum
    width, height = view["width"], view["height"]
    # Compare camera-axis and off-axis rays independently against K @ [X/Z, Y/Z, 1].
    for x, y, z, u, v in [(0, 0, 3, 296, 247), (0.4, -0.3, 2, 404, 178), (-0.3, 0.5, 2, 215, 362)]:
        world = Gf.Vec4d(4 + 0.6 * x + 0.8 * z, -2 + 0.8 * x - 0.6 * z, 3 + y, 1)
        clip = world * frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
        assert clip[3] > 0
        edge_x = (1 + clip[0] / clip[3]) * width / 2
        edge_y = (1 - clip[1] / clip[3]) * height / 2
        assert (edge_x - 0.5, edge_y - 0.5) == pytest.approx((u, v), abs=1e-4)


@pytest.mark.parametrize(("path", "value", "error"), [
    (("unsupported",), {}, "unknown fields"),
    (("objects",), [], "nonempty"),
    (("lights",), [], "nonempty"),
    (("objects", 0, "id"), "../escape", "safe USD identifier"),
    (("objects", 0, "shape"), "asset", "shape"),
    (("objects", 0, "center"), [0, float("nan"), 0], "center"),
    (("objects", 0, "size"), [0, 1, 1], "size"),
    (("objects", 0, "size"), [1e-100, 1, 1], "size transform"),
    (("objects", 0, "center"), [1.7e308, 0, 0], "center transform"),
    (("objects", 0, "rotation"), "0 0 0", "rotation"),
    (("objects", 0, "color"), [1, -0.1, 0], "color"),
    (("objects", 0, "roughness"), True, "roughness"),
    (("objects", 0, "metallic"), "0.5", "metallic"),
    (("objects", 0, "vertices"), [], "unknown fields"),
    (("objects", 3, "faces"), [[0, 1, 5]], "faces"),
    (("objects", 3, "faces"), [[0, 1, 1]], "faces"),
    (("objects", 3, "faces"), [[0, 1.0, 2]], "faces"),
    (("objects", 3, "vertices", 0, 0), -0.51, "vertices"),
    (("lights", 0, "texture"), "external.exr", "unknown fields"),
    (("lights", 0, "intensity"), -1, "intensity"),
    (("lights", 0, "intensity"), 1e100, "USD float range"),
    (("lights", 1, "center"), None, "center"),
    (("lights", 1, "center"), [0, 1.7e308, 0], "center transform"),
    (("lights", 1, "radius"), float("inf"), "radius"),
    (("lights", 2, "radius"), 1, "unknown fields"),
    (("lights", 2, "height"), -1, "height"),
    (("views", 0, "slot"), True, "slot"),
    (("views", 0, "width"), 0, "dimensions"),
    (("views", 0, "K", 0, 0), 0, "focal lengths"),
    (("views", 0, "K", 0, 1), 0.1, "skew"),
    (("views", 0, "K", 0, 2), 1e100, "filmback"),
    (("views", 0, "c2w", 0, 0), 2, "rigid"),
    (("views", 0, "c2w", 2, 1), -1, "right-handed"),
    (("views", 0, "c2w", 3, 0), 0.1, "affine"),
    (("views", 0, "c2w", 0, 3), 1.7e308, "c2w translation"),
])
def test_author_rejects_bad_payload_before_authoring(scene, view, path, value, error):
    from pxr import Usd

    payload = dict(scene, views=[view])
    parent = payload
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = value
    views = payload.pop("views")
    stage = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match=error):
        author(stage, payload, views)
    assert not stage.GetRootLayer().rootPrims


def test_author_rejects_rtx_bounds_overflow_before_authoring(scene, view):
    from pxr import Usd

    crate = scene["objects"][0]
    crate.update(center=[1.6e38, 0, 0], size=[3e38, 3e38, 1], rotation=[0, 0, 0])
    author(Usd.Stage.CreateInMemory(), scene, [view])
    stage = Usd.Stage.CreateInMemory()
    unchanged = stage.GetRootLayer().ExportToString()
    crate["rotation"] = [0, 0, 45]
    with pytest.raises(ValueError, match="transform bounds exceed RTX float range"):
        author(stage, scene, [view])
    assert stage.GetRootLayer().ExportToString() == unchanged

    crate.update(center=[1.7e308, 0, 0], size=[1.7e308, 1, 1])
    with pytest.raises(ValueError, match="center transform"):
        author(stage, scene, [view])
    assert stage.GetRootLayer().ExportToString() == unchanged


@pytest.mark.parametrize("group", ["objects", "lights", "views"])
def test_author_rejects_duplicate_ids_and_slots(scene, view, group):
    from pxr import Usd

    views = [view]
    values = views if group == "views" else scene[group]
    values.append(values[0].copy())
    stage = Usd.Stage.CreateInMemory()
    with pytest.raises(ValueError, match=f"{group} has duplicate identifier"):
        author(stage, scene, views)
    assert not stage.GetRootLayer().rootPrims
