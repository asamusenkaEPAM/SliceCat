"""Render five orthographic geometry guides for a consistent character sheet."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grey_prototype import make_prototype
from photo_texture import barycentric, grid


VIEWS = [
    ("FRONT", [0, -1, 0]),
    ("LEFT SIDE", [-1, 0, 0]),
    ("RIGHT SIDE", [1, 0, 0]),
    ("BACK", [0, 1, 0]),
    ("TOP", [0, 0, 1]),
]


def render_view(parts, direction):
    camera = np.array(direction, dtype=float)
    right = np.cross([0, 0, 1], camera)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1., 0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    axes = np.array([right, -up])
    projected = np.concatenate([part.vertices@axes.T for part in parts])
    low, high = projected.min(axis=0), projected.max(axis=0)
    scale = 3.
    offset = np.array([200, 236])-(low+high)*scale/2
    pixels = np.full((460, 400, 3), 250, dtype=np.uint8)
    depth = np.full((460, 400), -np.inf)
    light = np.array([-.3, -.5, .8])
    light /= np.linalg.norm(light)
    for part in parts:
        for ids in part.faces:
            world = part.vertices[ids]
            normal = np.cross(world[1]-world[0], world[2]-world[0])
            normal /= np.linalg.norm(normal)
            if normal@camera <= 1e-8:
                continue
            coords = world@axes.T*scale+offset
            shade = int(210+35*max(0, normal@light))
            for k in range(1, len(ids)-1):
                indices = [0, k, k+1]
                tri = coords[indices]
                minimum = np.maximum([0, 0], np.floor(tri.min(axis=0)).astype(int))
                maximum = np.minimum([400, 460], np.ceil(tri.max(axis=0)).astype(int)+1)
                xy = grid(*minimum, *(maximum-minimum))
                weights = barycentric(xy+.5, tri)
                inside = (weights >= -1e-9).all(axis=1)
                x, y = xy[inside].T
                weights = weights[inside]
                z = weights@(world[indices]@camera)
                keep = z > depth[y, x]
                pixels[y[keep], x[keep]] = shade
                depth[y[keep], x[keep]] = z[keep]
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/grey-views/geometry.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1200, 1000), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    parts, _ = make_prototype()
    for i, (name, camera) in enumerate(VIEWS):
        x, y = (i % 3)*400, (i // 3)*500
        sheet.paste(render_view(parts, camera), (x, y))
        draw.text((x+200, y+475), name, fill=(55, 55, 55), anchor="mm", font=font)
    draw.multiline_text((830, 730), "SAME MODEL\nORTHOGRAPHIC\nSAME SCALE",
                        fill=(100, 100, 100), font=font, spacing=14)
    sheet.save(args.output)


if __name__ == "__main__":
    main()
