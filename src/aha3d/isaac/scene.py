"""Author a declarative, calibrated scene on a live OpenUSD stage."""

from __future__ import annotations

import math
import re
import struct
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


_FOCAL_LENGTH = 0.5  # 50 mm on a metre stage; projection only depends on the ratios.
_FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def _record(value, label, required, optional=()):
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{label} must be an object with string keys")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{label}: missing fields {sorted(missing)}, unknown fields {sorted(unknown)}")
    return value.copy()


def _number(value, label, *, low=-sys.float_info.max, high=sys.float_info.max, positive=False):
    if type(value) not in (int, float) or not low <= value <= high or (positive and value <= 0):
        raise ValueError(f"{label} must be a finite number in range")
    return float(value)


def _usd_float(value, label):
    if abs(value) <= _FLOAT32_MAX:
        encoded, = struct.unpack("f", struct.pack("f", value))
        if encoded or not value:
            return encoded
    raise ValueError(f"{label} is outside USD float range")


def _vector(value, length, label, **bounds):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be an array of {length} numbers")
    return tuple(_number(component, label, **bounds) for component in value)


def _matrix(value, size, label):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{label} must be a {size}x{size} matrix")
    return tuple(_vector(row, size, label) for row in value)


def _check_id(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{label}.id must be a safe USD identifier")


def _object(value, label):
    shape = value.get("shape") if isinstance(value, dict) else None
    if shape not in ("box", "sphere", "cylinder", "mesh"):
        raise ValueError(f"{label}.shape must be box, sphere, cylinder, or mesh")
    required = ("id", "shape", "center", "size")
    if shape == "mesh":
        required += ("vertices", "faces")
    obj = _record(value, label, required, ("rotation", "color", "roughness", "metallic"))
    _check_id(obj["id"], label)
    obj["center"] = _vector(obj["center"], 3, f"{label}.center")
    obj["size"] = _vector(obj["size"], 3, f"{label}.size", positive=True)
    obj["rotation"] = _vector(obj.get("rotation", [0, 0, 0]), 3, f"{label}.rotation")
    obj["color"] = _vector(obj.get("color", [0.5, 0.5, 0.5]), 3, f"{label}.color", low=0, high=1)
    for key, default in (("roughness", 0.6), ("metallic", 0)):
        obj[key] = _number(obj.get(key, default), f"{label}.{key}", low=0, high=1)
    if shape == "mesh":
        vertices, faces = obj["vertices"], obj["faces"]
        if not isinstance(vertices, list) or len(vertices) < 3 or not isinstance(faces, list) or not faces:
            raise ValueError(f"{label} requires at least three vertices and one face")
        obj["vertices"] = [_vector(point, 3, f"{label}.vertices", low=-0.5, high=0.5) for point in vertices]
        for face in faces:
            if (not isinstance(face, list) or len(face) < 3
                    or any(type(i) is not int or not 0 <= i < len(vertices) for i in face)
                    or len(set(face)) != len(face)):
                raise ValueError(f"{label}.faces must contain polygons of at least three distinct valid vertex indices")
    return obj


def _light(value, label):
    kind = value.get("type") if isinstance(value, dict) else None
    if kind not in ("dome", "sphere", "rect"):
        raise ValueError(f"{label}.type must be dome, sphere, or rect")
    dimensions = {"dome": {}, "sphere": {"radius": 0.1}, "rect": {"width": 1, "height": 1}}[kind]
    required = ("id", "type", "intensity")
    optional = ("color", "rotation", *dimensions)
    if kind == "dome":
        optional += ("center",)
    else:
        required += ("center",)
    light = _record(value, label, required, optional)
    _check_id(light["id"], label)
    light["center"] = _vector(light.get("center", [0, 0, 0]), 3, f"{label}.center")
    light["rotation"] = _vector(light.get("rotation", [0, 0, 0]), 3, f"{label}.rotation")
    light["color"] = _vector(light.get("color", [1, 1, 1]), 3, f"{label}.color", low=0, high=1)
    light["intensity"] = _usd_float(_number(light["intensity"], f"{label}.intensity", low=0), f"{label}.intensity")
    for key, default in dimensions.items():
        light[key] = _usd_float(_number(light.get(key, default), f"{label}.{key}", positive=True), f"{label}.{key}")
    return light


def validate_view(view: dict, label: str = "view") -> tuple[int, tuple[float, ...], tuple[float, ...]]:
    """Validate a calibrated view without importing USD.

    Raise ValueError for unsupported calibration. The stage author uses the
    returned slot, row-major USD transform and filmback parameters.
    """
    view = _record(view, label, ("slot", "width", "height", "K", "c2w"))
    slot, width, height = view["slot"], view["width"], view["height"]
    if (type(slot) is not int or slot < 0 or type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0):
        raise ValueError(f"{label} requires a nonnegative integer slot and positive integer dimensions")
    width = _number(width, f"{label}.width")
    height = _number(height, f"{label}.height")
    (fx, skew, cx), (yx, fy, cy), last = _matrix(view["K"], 3, f"{label}.K")
    if last != (0, 0, 1):
        raise ValueError(f"{label}.K must have last row [0, 0, 1]")
    if fx <= 0 or fy <= 0 or skew != 0 or yx != 0:
        raise ValueError(f"{label}.K must have positive focal lengths and no skew")
    c2w = _matrix(view["c2w"], 4, f"{label}.c2w")
    # Tolerate float32 pose roundoff, not scale, shear, or reflections.
    rotation = [row[:3] for row in c2w[:3]]
    x, y, z = rotation
    cross = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
    if (c2w[3] != (0, 0, 0, 1)
            or any(not math.isclose(sum(p * q for p, q in zip(a, b)), i == j, abs_tol=2e-4)
                   for i, a in enumerate(rotation) for j, b in enumerate(rotation[:i + 1]))
            or not all(math.isclose(a, b, abs_tol=2e-4) for a, b in zip(cross, z))):
        raise ValueError(f"{label}.c2w must be a right-handed rigid affine transform")
    for row in c2w[:3]:
        _usd_float(row[3], f"{label}.c2w translation")
    # OpenCV indices name pixel centers; the USD filmback spans raster edges.
    aperture = tuple(_usd_float(x, f"{label}.K filmback") for x in (
        _FOCAL_LENGTH * width / fx, _FOCAL_LENGTH * height / fy,
        _FOCAL_LENGTH * (width / 2 - (cx + 0.5)) / fx, _FOCAL_LENGTH * ((cy + 0.5) - height / 2) / fy,
    ))
    # USD looks along -Z with +Y up, and Gf uses row vectors.
    transform = tuple(sign * component for column, sign in zip(zip(*c2w), (1, -1, -1, 1))
                      for component in column)
    return slot, transform, aperture


def _unique(values, label, parse, key, *, nonempty=False):
    if not isinstance(values, list) or (nonempty and not values):
        qualifier = "a nonempty array" if nonempty else "an array"
        raise ValueError(f"{label} must be {qualifier}")
    parsed = {}
    for i, value in enumerate(values):
        item = parse(value, f"{label}[{i}]")
        identifier = item[key]
        if identifier in parsed:
            raise ValueError(f"{label} has duplicate identifier {identifier!r}")
        parsed[identifier] = item
    return parsed


def _check_rtx_transform(Gf, record, extent, label):
    for key in ("center", "rotation", "size"):
        for value in record.get(key, ()):
            _usd_float(value, f"{label}.{key} transform")
    if extent is None:
        return
    # Match the authored scale and RotateXYZ ops, then check before and after translation.
    x, y, z = record["rotation"]
    rotation = (Gf.Rotation(Gf.Vec3d.XAxis(), x) * Gf.Rotation(Gf.Vec3d.YAxis(), y)
                * Gf.Rotation(Gf.Vec3d.ZAxis(), z))
    scale = Gf.Matrix4d().SetScale(Gf.Vec3d(*record.get("size", (1, 1, 1))))
    bounds = Gf.BBox3d(Gf.Range3d(*(Gf.Vec3d(*p) for p in extent)),
                      scale * Gf.Matrix4d().SetRotate(rotation)).ComputeAlignedRange()
    for bound in (bounds.GetMin(), bounds.GetMax()):
        if any(not max(abs(offset), abs(center + offset)) <= _FLOAT32_MAX
               for center, offset in zip(record["center"], bound)):
            raise ValueError(f"{label} transform bounds exceed RTX float range")


def _parse_records(scene, views):
    scene = _record(scene, "scene", ("objects", "lights"))
    objects = _unique(scene["objects"], "scene.objects", _object, "id", nonempty=True)
    lights = _unique(scene["lights"], "scene.lights", _light, "id", nonempty=True)
    cameras = _unique(views, "views", validate_view, 0)
    return objects, lights, cameras


def author(stage: Usd.Stage, scene: dict, views: list[dict]) -> dict[int, str]:
    """Populate an empty live stage; the caller owns saving it and setting render rasters."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    objects, lights, cameras = _parse_records(scene, views)
    for name, obj in objects.items():
        if obj["shape"] == "mesh":
            obj["vertices"] = [Gf.Vec3f(*vertex) for vertex in obj["vertices"]]
            obj["extent"] = UsdGeom.Mesh.ComputeExtent(obj["vertices"])
        else:
            obj["extent"] = [Gf.Vec3f(-0.5), Gf.Vec3f(0.5)]
        _check_rtx_transform(Gf, obj, obj["extent"], f"scene.objects.{name}")
    for name, light in lights.items():
        extent = None
        if light["type"] != "dome":
            half = ((light["radius"],) * 3 if light["type"] == "sphere"
                    else (light["width"] / 2, light["height"] / 2, 0))
            extent = (tuple(-x for x in half), half)
        _check_rtx_transform(Gf, light, extent, f"scene.lights.{name}")

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for path in ("Objects", "Lights", "Cameras"):
        UsdGeom.Xform.Define(stage, f"/World/{path}")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    def place(prim, record):
        prim.AddTranslateOp().Set(Gf.Vec3d(*record["center"]))
        prim.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*record["rotation"]))

    shapes = {"box": UsdGeom.Cube, "sphere": UsdGeom.Sphere, "cylinder": UsdGeom.Cylinder, "mesh": UsdGeom.Mesh}
    for name, obj in objects.items():
        shape = obj["shape"]
        prim = shapes[shape].Define(stage, f"/World/Objects/{name}")
        if shape == "box":
            prim.CreateSizeAttr(1.0)
        elif shape in ("sphere", "cylinder"):
            prim.CreateRadiusAttr(0.5)
            if shape == "cylinder":
                prim.CreateHeightAttr(1.0)
                prim.CreateAxisAttr(UsdGeom.Tokens.z)
        else:
            prim.CreatePointsAttr(obj["vertices"])
            prim.CreateFaceVertexCountsAttr([len(face) for face in obj["faces"]])
            prim.CreateFaceVertexIndicesAttr([i for face in obj["faces"] for i in face])
            prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        prim.CreateExtentAttr(obj["extent"])
        place(prim, obj)
        prim.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*obj["size"]))

        material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*obj["color"]))
        for key in ("roughness", "metallic"):
            shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(obj[key])
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)

    light_types = {"dome": UsdLux.DomeLight, "sphere": UsdLux.SphereLight, "rect": UsdLux.RectLight}
    for name, light in lights.items():
        kind = light["type"]
        prim = light_types[kind].Define(stage, f"/World/Lights/{name}")
        prim.CreateIntensityAttr(light["intensity"])
        prim.CreateColorAttr(Gf.Vec3f(*light["color"]))
        place(prim, light)
        if kind == "sphere":
            prim.CreateRadiusAttr(light["radius"])
        elif kind == "rect":
            prim.CreateWidthAttr(light["width"])
            prim.CreateHeightAttr(light["height"])

    paths = {}
    for slot, (_, transform, aperture) in cameras.items():
        path = f"/World/Cameras/view_{slot}"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.MakeMatrixXform().Set(Gf.Matrix4d(*transform))
        camera.CreateFocalLengthAttr(_FOCAL_LENGTH)
        camera.CreateHorizontalApertureAttr(aperture[0])
        camera.CreateVerticalApertureAttr(aperture[1])
        camera.CreateHorizontalApertureOffsetAttr(aperture[2])
        camera.CreateVerticalApertureOffsetAttr(aperture[3])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1_000_000.0))
        paths[slot] = path
    return paths
