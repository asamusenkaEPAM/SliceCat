"""Register one frontal photograph in model space and sample it on each paper face."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from reportlab.lib.utils import ImageReader
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import Delaunay, QhullError


def image_samples(image, uv):
    return np.column_stack([map_coordinates(channel, [uv[:, 1], uv[:, 0]],
                                            order=1, mode="nearest", prefilter=False)
                            for channel in image.transpose(2, 0, 1)])


def barycentric(points, corners):
    basis = corners[1:] - corners[0]
    uv = (points - corners[0]) @ np.linalg.inv(basis)
    return np.column_stack((1 - uv.sum(axis=1), uv))


def grid(x0, y0, w, h):
    xx, yy = np.meshgrid(np.arange(x0, x0 + w), np.arange(y0, y0 + h))
    return np.column_stack([xx.ravel(), yy.ravel()])


class PhotoTexture:
    def __init__(self, mesh, anchors, photo, registration=None):
        config = json.loads(Path(registration).read_text(encoding="utf-8-sig")) if registration else {}
        with Image.open(photo) as source:
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
        self.image = np.asarray(rgba)[:, :, :3]
        self.mask = np.asarray(rgba.getchannel("A"))
        if "outline" in config:
            outline = Image.new("L", rgba.size)
            ImageDraw.Draw(outline).polygon([tuple(p) for p in config["outline"]], fill=255)
            self.mask = np.minimum(self.mask, np.asarray(outline))
        self.mesh = mesh
        self.front = mesh.vertices[:, [0, 2]].copy()
        self.front[:, 1] *= -1  # photo coordinates grow downwards
        self.tris = self.front[mesh.faces]
        self.depths = -mesh.vertices[mesh.faces, 1]
        lo, hi = self.front.min(axis=0), self.front.max(axis=0)
        self.interpolator = None
        marks = config.get("landmarks", {})
        if marks:
            unknown = marks.keys() - anchors.keys()
            if unknown or len(marks) < 3:
                raise ValueError(f"Нужны минимум три известные метки. Доступны: {', '.join(anchors)}")
            src = np.array([anchors[k] * [1, -1] for k in marks])
            dst = np.asarray(list(marks.values()), dtype=float)
            if dst.shape != src.shape or not np.all(np.isfinite(dst)):
                raise ValueError("Координаты каждой метки — пара пикселей [x, y].")
            design = np.column_stack([src, np.ones(len(src))])
            affine, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
            if rank != 3:
                raise ValueError("Метки должны занимать площадь на снимке.")
            pad = (hi - lo) * 1.5
            guards = np.array([[x, y] for x in (lo[0]-pad[0], hi[0]+pad[0])
                               for y in (lo[1]-pad[1], hi[1]+pad[1])])
            boundary = np.column_stack([guards, np.ones(4)]) @ affine
            control = np.vstack((src, guards))
            mapped = np.vstack((dst, boundary))
            try:
                triangulation = Delaunay(control)
            except QhullError as exc:
                raise ValueError("Не удалось построить привязку по меткам.") from exc
            t = triangulation.simplices
            if np.any(np.linalg.det(mapped[t][:, 1:] - mapped[t][:, :1]) *
                      np.linalg.det(control[t][:, 1:] - control[t][:, :1]) <= 0):
                raise ValueError("Метки перекрещиваются. Проверьте положение соседних точек.")
            self.interpolator = LinearNDInterpolator(triangulation, mapped)
        else:
            bounds = Image.fromarray(self.mask).getbbox()
            if not bounds:
                raise ValueError("Фотография полностью прозрачна.")
            p, q = np.array(bounds[:2]), np.array(bounds[2:]) - 1
            self.scale = min((q - p) / (hi - lo))
            self.offset = (p + q - self.scale * (lo + hi)) / 2

        # A mirrored tile of real fur extends the coat around the hidden sides.
        patch = config.get("fur_patch")
        if patch is None:
            chest = anchors["chest"] * [1, -1] if "chest" in anchors else (lo + hi) / 2
            xy = np.rint(self.project(chest[None, :])[0]).astype(int)
            # Find a fully opaque interior even for an offset transparent cutout.
            xy = np.clip(xy, 0, np.array(rgba.size)-1)
            r = max(1, min(rgba.size) // 80)
            x, y = xy
            if (min(x, y, rgba.width-1-x, rgba.height-1-y) < r or
                    self.mask[y-r:y+r+1, x-r:x+r+1].min() < 128):
                clearance = distance_transform_edt(np.pad(self.mask >= 128, 1))[1:-1, 1:-1]
                if not clearance.any():
                    raise ValueError("На фото нет непрозрачных пикселей для образца шерсти.")
                y, x = np.unravel_index(clearance.argmax(), clearance.shape)
                xy = np.array([x, y])
                r = min(r, int((clearance[y, x]-1) / 1.5))
            patch = [*(xy-r), *(xy+r+1)]
        x0, y0, x1, y1 = map(int, patch)
        if not (0 <= x0 < x1 <= rgba.width and 0 <= y0 < y1 <= rgba.height):
            raise ValueError("Образец шерсти fur_patch должен находиться внутри фото.")
        self.fur = self.image[y0:y1, x0:x1]
        self.fur_mean = np.median(self.fur.reshape(-1, 3), axis=0)
        if np.min(self.mask[y0:y1, x0:x1]) < 128:
            raise ValueError("Выберите fur_patch целиком внутри непрозрачной шерсти.")
        self.hidden = set(mesh.metadata.get("tail_faces", [])) if config.get("tail_hidden") else set()
        self.paws = config.get("paw_patches", {})

        # Only front-facing surfaces can be the closest surface on a closed solid.
        fronts = np.flatnonzero(mesh.face_normals[:, 1] < -1e-8)
        lower, upper = self.tris.min(axis=1), self.tris.max(axis=1)
        self.occluders = []
        for f in range(len(mesh.faces)):
            overlaps = (lower[fronts] < upper[f]).all(axis=1) & (upper[fronts] > lower[f]).all(axis=1)
            nearer = self.depths[fronts].max(axis=1) > self.depths[f].min() + 1e-6
            self.occluders.append(fronts[overlaps & nearer & (fronts != f)])

    def project(self, xy):
        if self.interpolator is None:
            return xy * self.scale + self.offset
        return self.interpolator(xy)

    def colors(self, face, weights):
        xyz = weights @ self.mesh.triangles[face]
        xy = xyz[:, [0, 2]] * [1, -1]
        tile = np.column_stack((xyz[:, 0] + 0.77 * xyz[:, 1], -xyz[:, 2] + 0.18 * xyz[:, 1])) / 19
        uv = (1 - abs(tile % 2 - 1)) * (np.array(self.fur.shape[1::-1]) - 1)
        colors = (0.30 * image_samples(self.fur, uv) + 0.70 * self.fur_mean).astype(np.uint8)
        if self.mesh.face_normals[face, 1] >= -1e-8 or face in self.hidden:
            return self.color_paws(xyz, colors)
        visible = np.ones(len(xy), dtype=bool)
        for other in self.occluders[face]:
            bary = barycentric(xy, self.tris[other])
            hidden = (bary.min(axis=1) >= -1e-8) & (bary @ self.depths[other] > -xyz[:, 1] + 1e-6)
            visible &= ~hidden
        uv = self.project(xy[visible])
        if len(uv):
            opacity = map_coordinates(self.mask, [uv[:, 1], uv[:, 0]], order=1,
                                      mode="constant", cval=0, prefilter=False)[:, None] / 255.
            sampled = image_samples(self.image, uv)
            if self.paws:
                opacity *= np.clip((xyz[visible, 2:3] - 19) / 13, 0, 1)
            colors[visible] = opacity * sampled + (1 - opacity) * colors[visible]
        return self.color_paws(xyz, colors)

    def color_paws(self, xyz, colors):
        # Crossed feet in a portrait occupy different depths. Register each
        # sock separately, wrapping it over the sides and the top of the toe.
        for side, rect in self.paws.items():
            if xyz[:, 2].min() > 18:
                break
            sign = -1 if side == "left" else 1
            lateral = xyz[:, 0] * sign
            u = np.clip((lateral - 2) / 17, 0.12, 0.88)
            if sign < 0:
                u = 1 - u
            v = np.clip(1 - (xyz[:, 2] + 0.24*(xyz[:, 1]+36)) / 15, 0, 1)
            puv = np.column_stack((rect[0] + u*(rect[2]-rect[0]), rect[1] + v*(rect[3]-rect[1])))
            mix = (np.clip((18 - xyz[:, 2])/4, 0, 1) * np.clip((lateral-1)/3, 0, 1) *
                   np.clip((23-lateral)/4, 0, 1) * np.clip((-xyz[:, 1]-18)/9, 0, 1))
            mix *= map_coordinates(self.mask, [puv[:, 1], puv[:, 0]], order=1, mode="constant") / 255.
            colors = (mix[:, None]*image_samples(self.image, puv) + (1-mix[:, None])*colors).astype(np.uint8)
        return colors

    def draw_face(self, pdf, face, triangle):
        corners = np.array([triangle[i] for i in self.mesh.faces[face]])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        span = hi - lo
        w, h = np.maximum(2, np.ceil(span * (240/25.4)).astype(int))
        pixels = (grid(0, 0, w, h) + 0.5) / [w, h]
        xy = np.column_stack((lo[0] + span[0]*pixels[:, 0], hi[1] - span[1]*pixels[:, 1]))
        weights = barycentric(xy, corners).clip(0, 1)
        weights /= weights.sum(axis=1, keepdims=True)
        bitmap = Image.fromarray(self.colors(face, weights).reshape(h, w, 3))
        pdf.saveState()
        path = pdf.beginPath()
        path.moveTo(*corners[0])
        for vertex in corners[1:]:
            path.lineTo(*vertex)
        path.close()
        pdf.clipPath(path, stroke=0)
        pdf.drawImage(ImageReader(bitmap), *lo, width=span[0], height=span[1])
        pdf.restoreState()

    def preview(self, output):
        views = []
        for yaw, tilt in ((0, 0), (32, 8), (150, 8)):
            a, b = np.radians([yaw, tilt])
            right = np.array([np.cos(a), np.sin(a), 0])
            camera = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
            axes = np.array([right, -np.cross(camera, right)])
            xy = self.mesh.vertices @ axes.T
            xy = (xy - xy.min(axis=0)) * 3.5 + 10
            w, h = np.ceil(xy.max(axis=0) + 11).astype(int)
            depth = np.full((h, w), -np.inf)
            rgb = np.full((h, w, 3), [245, 243, 240], dtype=np.uint8)
            for f, ids in enumerate(self.mesh.faces):
                normal = self.mesh.face_normals[f]
                if normal @ camera <= 1e-8:
                    continue
                corners = xy[ids]
                lo, hi = np.floor(corners.min(axis=0)).astype(int), np.ceil(corners.max(axis=0)).astype(int)
                pixels = grid(*lo, *(hi-lo+1))
                weights = barycentric(pixels + 0.5, corners)
                px, py = pixels.T
                z = weights @ (self.mesh.vertices[ids] @ camera)
                keep = (weights.min(axis=1) >= -1e-8) & (z > depth[py, px])
                if keep.any():
                    shade = 0.88 + 0.12 * max(0., normal @ (camera * 0.8 + [0, 0, 0.2]))
                    rgb[py[keep], px[keep]] = self.colors(f, weights[keep]) * shade
                    depth[py[keep], px[keep]] = z[keep]
            views.append(Image.fromarray(rgb))
        canvas = Image.new("RGB", (sum(v.width for v in views)+48, max(v.height for v in views)+24),
                           (245, 243, 240))
        x = 12
        for view in views:
            canvas.paste(view, (x, canvas.height - view.height - 12))
            x += view.width + 12
        canvas.save(output)
