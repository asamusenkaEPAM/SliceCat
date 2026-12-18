"""An isolated visual prototype for approving a compact cat and larger eyes."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/slicecat/scripts"))
import reference_cat as base
from color_reference import ReferenceTexture, viewer
from photo_texture import barycentric, grid, image_samples


BODY_HEIGHT = 47.
HEAD_SCALE = np.array([1.05, .88, 1.08])
HEAD_ANCHOR = np.array([0., 0., 54.])
HEAD_POSITION = np.array([0., 0., BODY_HEIGHT])
EAR_SCALE = .816
EAR_INSET = .8


def roof_height(head, y):
    front, back = head.vertices[[5, 13]]
    return front[2] + (y-front[1]) * (back[2]-front[2]) / (back[1]-front[1])


def make_prototype():
    original = base.make_model()
    parts = base.make_model()
    for i in (0, 2, 3):
        parts[i].vertices = (original[i].vertices-HEAD_ANCHOR)*HEAD_SCALE+HEAD_POSITION
    for i in (2, 3):
        ear = parts[i].vertices
        # Shorten the ears relative to the sloped roof, preserving the glue plane.
        roof = roof_height(parts[0], ear[:, 1])
        ear[:, 2] = roof + EAR_SCALE * (ear[:, 2]-roof)
        ear[:, 0] -= np.sign(ear[:, 0]) * EAR_INSET
    body = parts[1].vertices
    body[:, 0] = np.sign(body[:, 0])*np.where(body[:, 2] > 0, 23., 26.)
    body[:, 2] *= BODY_HEIGHT/54
    # Extend or trim each longitudinal edge to the back wall. This keeps
    # all side panels planar and leaves the tip in its original position.
    tail = parts[8].vertices
    rear_normal = np.array([0., 1., (body[2, 1]-body[6, 1])/BODY_HEIGHT])
    edges = tail[5:] - tail[:5]
    distance = (body[2] - tail[:5]) @ rear_normal
    tail[:5] += edges * (distance / (edges @ rear_normal))[:, None]
    for i, sign in ((4, -1), (5, 1)):
        points = original[i].vertices.copy()
        points[:, 0] = sign*16+(points[:, 0]-sign*16)*1.17
        points[:, 2] *= .97
        points[:2, 1] = -32
        points[4:6, 1] = -22
        points[2:4, 1] = -16
        points[6:8, 1] = -16+5*points[6:8, 2]/BODY_HEIGHT
        parts[i] = base.solid(original[i].name, points)
    for i, sign in ((6, -1), (7, 1)):
        points = original[i].vertices.copy()
        inner = abs(points[:, 0]) < 24
        points[inner, 0] = sign*(26-3*points[inner, 2]/BODY_HEIGHT)
        points[~inner, 0] = sign*34.5
        parts[i] = base.solid(original[i].name, points)
    return parts, original


class PrototypeTexture(ReferenceTexture):
    def __init__(self, parts, originals, photo, registration, portrait=None, coat=None):
        self.prototype_parts = parts
        self.portrait = None
        super().__init__(originals, photo, registration)
        if portrait:
            with Image.open(portrait) as image:
                self.portrait = np.asarray(image.convert("RGB"))
            with Image.open(coat) as image:
                self.coat = np.asarray(image.convert("RGB"))
            self.coat_gain = np.ones(3)
            self.maps = {}
            front = originals[0].vertices[:8]
            self.face_min = front[:, [0, 2]].min(axis=0)
            self.face_span = np.ptp(front[:, [0, 2]], axis=0)
            self.face_origin = front[0]
            normal = np.cross(front[1]-front[0], front[2]-front[0])
            self.face_normal = normal/np.linalg.norm(normal)
            return
        # Enlarge the photographed eyes locally, retaining their real iris
        # texture. Their surrounding rings constrain the rest of the face.
        config = json.loads(registration.read_text(encoding="utf-8"))
        region = config["model_surfaces"]["0"]
        model = np.array(region["model_xz"], dtype=float)
        pixels = np.array(region["photo_xy"], dtype=float)
        source_map = LinearNDInterpolator(model, pixels)
        def enlarged_eyes(points):
            warped = points.copy()
            for sign in (-1, 1):
                target = np.array([sign*13.6, 80.5])
                source = np.array([sign*12., 82.])
                delta = points-target
                radius = np.linalg.norm(delta/[6.2, 6.2], axis=1)
                fade = np.clip((1.8-radius)/.8, 0, 1)
                weight = fade*fade*(3-2*fade)
                shift = source-target+delta*(1/1.28-1)
                warped += shift*weight[:, None]
            return source_map(warped)
        self.maps[0] = enlarged_eyes

    def colors(self, component, face, xyz):
        canonical = xyz.copy()
        if component in (0, 2, 3):
            restored = xyz.copy()
            if component in (2, 3):
                roof = roof_height(self.prototype_parts[0], xyz[:, 1])
                restored[:, 2] = roof + (xyz[:, 2]-roof)/EAR_SCALE
                restored[:, 0] += (-1 if component == 2 else 1)*EAR_INSET
            canonical = (restored-HEAD_POSITION)/HEAD_SCALE+HEAD_ANCHOR
        elif component == 1:
            canonical[:, 2] = xyz[:, 2]*54/BODY_HEIGHT
            canonical[:, 0] = xyz[:, 0]*(23-6*xyz[:, 2]/BODY_HEIGHT)/(26-3*xyz[:, 2]/BODY_HEIGHT)
        elif component in (4, 5):
            sign = -1 if component == 4 else 1
            canonical[:, 0] = sign*16+(xyz[:, 0]-sign*16)/1.17
            canonical[:, 1] += 3
            canonical[:, 2] /= .97
        elif component in (6, 7):
            canonical[:, 0] /= 1.08
        colors = super().colors(component, face, canonical)
        if self.portrait is not None and component == 0:
            uv = (canonical[:, [0, 2]]-self.face_min)/self.face_span
            uv[:, 1] = 1-uv[:, 1]
            for center in ([.285, .42], [.715, .42]):
                delta = uv-center
                radius = np.linalg.norm(delta/[.115, .145], axis=1)
                fade = np.clip((1.7-radius)/.7, 0, 1)
                weight = fade*fade*(3-2*fade)
                uv += delta*(1/1.12-1)*weight[:, None]
            rgb = image_samples(self.portrait, uv*(np.array(self.portrait.shape[1::-1])-1))
            distance = abs((canonical-self.face_origin)@self.face_normal)
            t = np.clip(distance/9, 0, 1)
            blend = 1-t*t*(3-2*t)
            colors = colors*(1-blend[:, None])+rgb*blend[:, None]
        if component in (4, 5):
            center = -16 if component == 4 else 16
            local = xyz[:, 0]-center
            # Three fine toe creases follow the broad fronts of the feet.
            distance = np.minimum.reduce([abs(local-offset) for offset in (-4., 0., 4.)])
            marks = np.exp(-(distance/.24)**2)
            marks *= np.clip((xyz[:, 2]-.5)/1.2, 0, 1)*np.clip((6-xyz[:, 2])/2, 0, 1)
            marks *= np.clip((-xyz[:, 1]-27)/2, 0, 1)
            colors = colors*(1-.32*marks[:, None])
        return colors.astype("uint8")

    def bitmap(self, component, face, coords, density=10):
        # The face-map belongs to the new shell, while colors are sampled in
        # the source model's anatomy coordinates.
        part = self.prototype_parts[component]
        world = part.vertices[part.faces[face]]
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        target = np.maximum(2, np.ceil((hi-lo)*density).astype(int))
        width, height = target*2
        pixels = (grid(0, 0, width, height)+.5)/[width, height]
        xy = lo+pixels*(hi-lo)
        xy[:, 1] = hi[1]-pixels[:, 1]*(hi[1]-lo[1])
        weights = barycentric(xy, coords[:3])
        image = Image.fromarray(self.colors(component, face, weights@world[:3]).reshape(height, width, 3))
        return image.resize(tuple(target), Image.Resampling.LANCZOS), lo, hi

    @lru_cache(maxsize=96)
    def face_map(self, component, face):
        part = self.prototype_parts[component]
        coords = np.array([part.flat[face][i] for i in part.faces[face]])
        image, lo, hi = self.bitmap(component, face, coords, density=8)
        return image, lo, hi, coords


def studio_render(path, parts, texture=None, contact_shadows=True):
    # Supersampled depth-buffered triangles use the actual folded geometry.
    camera = np.array([.48, -1., .27])
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    axes = np.array([right, -up])
    light = np.array([-.6, -.8, 1.5])
    light /= np.linalg.norm(light)
    blockers = []
    for part in parts:
        planes = []
        for ids in part.faces:
            points = part.vertices[ids]
            n = np.cross(points[1]-points[0], points[2]-points[0])
            n /= np.linalg.norm(n)
            planes.append((n, -points[0]@n))
        blockers.append(planes)

    def shadow_at(points, component):
        visibility = np.zeros(len(points))
        for offset_light in ([0, 0, 0], [.15, .04, 0], [-.15, -.04, 0]):
            direction = light+offset_light
            blocked = np.zeros(len(points), dtype=bool)
            for other, planes in enumerate(blockers):
                if other == component:
                    continue
                enter = np.full(len(points), .02)
                leave = np.full(len(points), np.inf)
                valid = np.ones(len(points), dtype=bool)
                for n, d in planes:
                    signed = points@n+d
                    denominator = n@direction
                    if abs(denominator) < 1e-9:
                        valid &= signed <= 0
                    elif denominator < 0:
                        enter = np.maximum(enter, -signed/denominator)
                    else:
                        leave = np.minimum(leave, -signed/denominator)
                blocked |= valid & (enter < leave) & (leave > .02)
            visibility += ~blocked
        return .70+.30*visibility/3
    projected = np.concatenate([p.vertices@axes.T for p in parts])
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    scale = 7.
    size = np.ceil((upper-lower)*scale+[140, 160]).astype(int)
    width, height = size
    offset = [70, 65]-lower*scale
    background = Image.new("RGB", (width, height), (247, 247, 245))
    shadow = Image.new("L", (width, height))
    painter = ImageDraw.Draw(shadow)
    for part in parts:
        xyz = part.vertices.copy()
        xyz -= xyz[:, 2:3]/light[2]*light
        coords = xyz@axes.T*scale+offset
        hull = ConvexHull(coords)
        painter.polygon([tuple(v) for v in coords[hull.vertices]], fill=56)
    background.paste((85, 80, 76), mask=shadow.filter(ImageFilter.GaussianBlur(17)))
    frame = np.array(background)
    depth = np.full((height, width), -np.inf)
    for component, part in enumerate(parts):
        for face, ids in enumerate(part.faces):
            xyz = part.vertices[ids]
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            normal /= np.linalg.norm(normal)
            if normal@camera <= 1e-7:
                continue
            coords = xyz@axes.T*scale+offset
            if texture:
                image, lo, hi, paper = texture.face_map(component, face)
            lighting = .70+.30*max(0, normal@light)+.08*max(0, normal[2])
            for k in range(1, len(ids)-1):
                idx = [0, k, k+1]
                triangle = coords[idx]
                low = np.maximum(0, np.floor(triangle.min(axis=0)).astype(int))
                high = np.minimum(size, np.ceil(triangle.max(axis=0)).astype(int)+1)
                xy = grid(*low, *(high-low))
                weights = barycentric(xy+.5, triangle)
                inside = (weights >= -1e-9).all(axis=1)
                xx, yy = xy[inside].T
                weights = weights[inside]
                z = weights@(xyz[idx]@camera)
                keep = z > depth[yy, xx]
                xx, yy = xx[keep], yy[keep]
                if not len(xx):
                    continue
                if texture:
                    uv = (weights[keep]@paper[idx]-lo)/(hi-lo)
                    uv[:, 1] = 1-uv[:, 1]
                    rgb = image_samples(np.asarray(image), uv*image.size-.5).astype(float)
                else:
                    rgb = np.full((len(xx), 3), [233., 233., 230.])
                world_points = weights[keep]@xyz[idx]
                illumination = (lighting*shadow_at(world_points, component) if contact_shadows
                                else np.full(len(world_points),lighting))
                frame[yy, xx] = np.clip(rgb*illumination[:, None], 0, 255)
                depth[yy, xx] = z[keep]
    Image.fromarray(frame).resize(tuple((size*.9).astype(int)), Image.Resampling.LANCZOS).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"output/grey-prototype")
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--coat", type=Path)
    args = parser.parse_args()
    if bool(args.portrait) != bool(args.coat):
        parser.error("--portrait and --coat must be provided together.")
    args.output.mkdir(parents=True, exist_ok=True)
    parts, originals = make_prototype()
    for part in parts:
        base.unfold(part)
    texture = PrototypeTexture(parts, originals, ROOT/"examples/grey-cat/photo.png",
                               ROOT/"output/grey-cat-release/registration.json",
                               args.portrait, args.coat)
    studio_render(args.output/"cat.png", parts, texture)
    studio_render(args.output/"shape.png", parts)
    placements = base.packing(parts)
    base.export_obj(args.output/"cat.obj", parts, placements)
    base.export_mapping(args.output/"cat.json", parts, placements)
    # Use the same new face geometry when building the interactive viewer.
    view_texture = SimpleNamespace(parts=parts, face_map=texture.face_map)
    viewer(args.output/"cat.html", view_texture, ROOT/"skills/slicecat/assets/viewer.html",
           args.output/"cat.obj")
    html_path = args.output/"cat.html"
    html = html_path.read_text(encoding="utf-8")
    html = html.replace(
        "        for (let i=1;i+1<face.ids.length;i++) {",
        """        const world = face.ids.slice(0,3).map(i => vertices[i]);
        const normal = cross(subtract(world[1],world[0]), subtract(world[2],world[0]));
        const length = Math.hypot(...normal);
        const lighting = .70+.30*Math.max(0,dot(normal.map(x=>x/length),[-.333,-.444,.833]))
            +.08*Math.max(0,normal[2]/length);
        for (let i=1;i+1<face.ids.length;i++) {""")
    html = html.replace(
        "pixels[j]=entry.pixels[ty*image.width+tx];",
        """const color=entry.pixels[ty*image.width+tx];
                const red=Math.min(255,Math.round((color&255)*lighting));
                const green=Math.min(255,Math.round(((color>>>8)&255)*lighting));
                const blue=Math.min(255,Math.round(((color>>>16)&255)*lighting));
                pixels[j]=(255<<24)|(blue<<16)|(green<<8)|red;""")
    html = html.replace("Ваш кот", "Серый кот · прототип")
    html = html.replace("Базовая модель кота", "Серый кот · прототип")
    html_path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
