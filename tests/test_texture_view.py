"""Check the viewer rasterizer against the projected silhouette (requires Node.js)."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from shapely import contains_xy, union_all
from shapely.geometry import Polygon

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/slicecat/scripts"
sys.path.insert(0, str(SCRIPTS))
import reference_cat
import painted_net


# Supply a constant material and capture the actual canvas pixel buffer.
CANVAS = """
const {w,h,points,faces} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const width=w, height=h, canvas={width:w,height:h};
const ctx={
    createImageData:()=>({data:new Uint8ClampedArray(w*h*4)}),
    putImageData:f=>process.stdout.write(Buffer.from(f.data))
};
const textureData=faces.map(f=>({pixels:[0xff404040],uv:f.ids.map(()=>[0,0])}));
const textureImages=faces.map(()=>({complete:true,naturalWidth:1,width:1,height:1}));
"""


class TextureViewTest(unittest.TestCase):
    def test_solid_material_covers_silhouette(self):
        self.check_silhouette(reference_cat.make_model())

    def test_compact_silhouette(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'baseline'
            painted_net.save_snapshot(painted_net.BUNDLED_TEMPLATE, folder)
            parts, _ = painted_net.load_snapshot(folder)
            self.check_silhouette(parts)

    def check_silhouette(self, parts):
        vertices = np.concatenate([part.vertices for part in parts])
        faces = []
        offset = 0
        for part in parts:
            for face in part.faces:
                faces.append({"ids": (offset + np.array(face)).tolist(), "texture": len(faces)})
            offset += len(part.vertices)
        renderer = CANVAS + (SCRIPTS / "texture_view.js").read_text() + "\ndrawTexture(points);"
        for yaw in (0, 90, 180, 37, 146):
            with self.subTest(yaw=yaw):
                a, b = np.radians([yaw, 6])
                right = np.array([np.cos(a), np.sin(a), 0])
                camera = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
                projected = vertices @ np.array([right, -np.cross(camera, right), camera]).T
                xy = projected[:, :2]
                xy *= 3.37
                xy += 10 - xy.min(axis=0)
                w, h = np.ceil(xy.max(axis=0) + 10).astype(int)
                polygons = [Polygon(xy[f["ids"]]) for f in faces]
                silhouette = union_all([p for p in polygons if p.area > 1e-7])
                rows, cols = np.mgrid[:h, :w]
                inside = contains_xy(silhouette.buffer(-1e-6), cols + .5, rows + .5)
                data = dict(w=int(w), h=int(h), points=projected.tolist(), faces=faces)
                rgba = subprocess.check_output(["node", "-e", renderer], input=json.dumps(data).encode())
                frame = np.frombuffer(rgba, dtype="uint8").reshape(h, w, 4)
                self.assertTrue(np.all(frame[inside] == [64, 64, 64, 255]))
