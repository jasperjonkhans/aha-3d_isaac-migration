"""Mount a pre-imported robot in an AHA-3D scene using host OpenUSD."""

import argparse
import math
import os
import tempfile
from pathlib import Path

from pxr import Tf, Usd, UsdGeom, UsdPhysics


def compose(scene, robot, out, xyz, yaw_deg):
    """Write a thin assembly layer. Neither input stage is edited or flattened."""
    if out.suffix != ".usda":
        raise ValueError("Choose a new .usda file for --out")
    if not all(math.isfinite(v) for v in (*xyz, yaw_deg)):
        raise ValueError("Placement coordinates and yaw must be finite")

    environment = Usd.Stage.Open(str(scene))
    asset = Usd.Stage.Open(str(robot))
    for stage, path in ((environment, scene), (asset, robot)):
        if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
            raise ValueError(f"{path} must use Z-up and metres")
    if not environment.GetPrimAtPath("/World") or environment.GetPrimAtPath("/World/Robot"):
        raise ValueError("The scene must have /World and a free /World/Robot path")
    if not asset.GetDefaultPrim():
        raise ValueError("The robot USD needs a default prim")
    for prim in Usd.PrimRange(asset.GetDefaultPrim()):
        xform = UsdGeom.Xformable(prim)
        if xform and xform.GetResetXformStack():
            raise ValueError(f"{prim.GetPath()} resets its transform and would ignore the mount")

    def relative(path):
        name = Path(os.path.relpath(path, out.parent)).as_posix()
        return name if name.startswith("../") else "./" + name

    out.parent.mkdir(parents=True, exist_ok=True)
    # Compose beside the destination so all relative paths resolve during validation.
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".usda") as temp:
        stage = Usd.Stage.CreateNew(temp.name)
        layer = stage.GetRootLayer()
        layer.subLayerPaths = [relative(scene)]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(asset))

        mount = UsdGeom.Xform.Define(stage, "/World/Robot")
        mount.AddTranslateOp().Set(tuple(xyz))
        mount.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_deg)
        model = stage.OverridePrim("/World/Robot/Model")
        model.GetReferences().AddReference(relative(robot))
        if errors := stage.GetCompositionErrors():
            raise ValueError(f"OpenUSD could not compose the assembly. {errors[0]}")
        layer.Save()
        os.link(temp.name, out)  # Publish only a complete layer and never replace an existing file.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Reconstructed environment USD")
    parser.add_argument("--robot", type=Path, required=True, help="Robot USD exported from URDF")
    parser.add_argument("--out", type=Path, required=True, help="New .usda assembly file")
    parser.add_argument("--xyz", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="Mount in metres under /World")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Rotation around +Z in degrees")
    args = parser.parse_args(argv)
    try:
        compose(**vars(args))
    except (OSError, ValueError, Tf.ErrorException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
