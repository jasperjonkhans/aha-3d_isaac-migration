"""Offline save, relocate and reopen checks for the optional robot mount."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics

from aha3d.isaac.scene import author


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/isaac"))
    import compose_robot

    return compose_robot


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "work cell"
    directory.mkdir()
    scene = directory / "scene.usda"
    robot = directory / "arm.usdc"
    env = Usd.Stage.CreateNew(str(scene))
    author(env, {
        "objects": [{"id": "bench", "shape": "box", "center": [0, 0, 0.4], "size": [2, 1, 0.8]}],
        "lights": [{"id": "sky", "type": "dome", "intensity": 1}],
    }, [{
        "slot": 0, "width": 640, "height": 480, "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "c2w": [[1, 0, 0, 0], [0, 0, 1, -2], [0, -1, 0, 1], [0, 0, 0, 1]],
    }])
    env.GetRootLayer().Save()

    asset = Usd.Stage.CreateNew(str(robot))
    UsdGeom.SetStageUpAxis(asset, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(asset, 1)
    root = UsdGeom.Xform.Define(asset, "/arm")
    root.AddTranslateOp().Set((0.125, 0, 0))
    asset.SetDefaultPrim(root.GetPrim())
    for name in ("base", "link"):
        body = UsdGeom.Xform.Define(asset, f"/arm/{name}")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(asset, "/arm/joint")
    joint.CreateBody0Rel().SetTargets(["/arm/base"])
    joint.CreateBody1Rel().SetTargets(["/arm/link"])
    asset.GetRootLayer().Save()
    return scene, robot, directory / "output" / "mounted.usda"


def test_relocated_assembly_keeps_cameras_joint_targets_and_local_pose(tool, inputs, tmp_path):
    scene, robot, out = inputs
    sources = (scene.read_bytes(), robot.read_bytes())
    tool.main(["--scene", str(scene), "--robot", str(robot), "--out", str(out),
               "--xyz", "-0.4", "0.2", "0.8", "--yaw-deg", "90"])
    assert sources == (scene.read_bytes(), robot.read_bytes())
    assert str(tmp_path) not in out.read_text()
    moved = tmp_path / "relocated"
    shutil.move(scene.parent, moved)
    stage = Usd.Stage.Open(str(moved / "output" / out.name))
    assert not stage.GetCompositionErrors()
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.Camera.Get(stage, "/World/Cameras/view_0")
    assert UsdGeom.Cube.Get(stage, "/World/Objects/bench")
    path = "/World/Robot/Model"
    model = UsdGeom.Xform.Get(stage, path)
    assert tuple(model.GetLocalTransformation().ExtractTranslation()) == (0.125, 0, 0)
    pose = model.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert tuple(pose.ExtractTranslation()) == pytest.approx((-0.4, 0.325, 0.8))
    joint = UsdPhysics.RevoluteJoint.Get(stage, path + "/joint")
    assert joint.GetBody0Rel().GetTargets() == [path + "/base"]
    assert joint.GetBody1Rel().GetTargets() == [path + "/link"]
    assert stage.GetPrimAtPath(path + "/link").HasAPI(UsdPhysics.RigidBodyAPI)


def test_refuse_overwrite_and_second_mount(tool, inputs):
    scene, robot, out = inputs
    original = scene.read_bytes()
    with pytest.raises(FileExistsError):
        tool.compose(scene, robot, scene, (0, 0, 0), 0)
    assert scene.read_bytes() == original
    tool.compose(scene, robot, out, (0, 0, 0), 0)
    other = out.with_name("duplicate.usda")
    with pytest.raises(ValueError, match="/World/Robot"):
        tool.compose(out, robot, other, (0, 0, 0), 0)
    assert not other.exists()


@pytest.mark.parametrize("issue", ["upAxis", "units", "default prim", "resets"])
def test_reject_incompatible_assets(tool, inputs, issue):
    scene, robot, out = inputs
    stage = Usd.Stage.Open(str(scene if issue == "upAxis" else robot))
    if issue == "upAxis":
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    elif issue == "units":
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    elif issue == "default prim":
        stage.ClearDefaultPrim()
    else:
        UsdGeom.Xform.Get(stage, "/arm/link").SetResetXformStack(True)
    stage.GetRootLayer().Save()
    message = "Z-up and metres" if issue in {"upAxis", "units"} else issue
    with pytest.raises(ValueError, match=message):
        tool.compose(scene, robot, out, (0, 0, 0), 0)
    assert not out.exists()


def test_missing_nested_reference_does_not_publish_a_broken_stage(tool, inputs):
    scene, robot, out = inputs
    stage = Usd.Stage.Open(str(robot))
    stage.GetDefaultPrim().GetReferences().AddReference("./missing.usda")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="could not compose"):
        tool.compose(scene, robot, out, (0, 0, 0), 0)
    assert not out.exists()
