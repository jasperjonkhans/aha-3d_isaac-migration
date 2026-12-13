"""Use real USD cameras and a synthetic RGB marker in place of Isaac's RTX capture."""

import sys
from unittest.mock import Mock

from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdShade

from aha3d.isaac import kit


def capture_marker(app, camera_path, size):
    stage = app.stage
    marker = UsdGeom.Cube.Get(stage, '/World/Objects/marker')
    center = marker.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    frustum = UsdGeom.Camera.Get(stage, camera_path).GetCamera().frustum
    clip = Gf.Vec4d(*center, 1) * frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    assert clip[3] > 0
    x = round((1 + clip[0] / clip[3]) * size[0] / 2)
    y = round((1 - clip[1] / clip[3]) * size[1] / 2)
    material, _ = UsdShade.MaterialBindingAPI(marker.GetPrim()).ComputeBoundMaterial()
    shader, _, _ = material.ComputeSurfaceSource()
    rgb = tuple(round(v * 255) for v in shader.GetInput('diffuseColor').Get())
    image = Image.new('RGB', size)
    image.paste(rgb, (x - 12, y - 12, x + 12, y + 12))
    return image


if __name__ == '__main__':
    assert sys.argv[1:4] == ['-u', '-m', 'aha3d.isaac.kit']
    del sys.argv[1:4]
    app = Mock(stage=Usd.Stage.CreateInMemory())
    kit.start_app = lambda gpu: app
    kit._new_stage = lambda: app.stage
    kit._capture_rgb = capture_marker
    kit._main()
