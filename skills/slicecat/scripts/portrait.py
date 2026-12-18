"""Register a separate painted portrait to the front panel without stretching it."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import Polygon, Point

from photo_texture import image_samples


KEYS = ('left_eye', 'right_eye', 'nose')
EYES = np.array([[.30, .405], [.70, .405]])


def landmarks(path, size=None):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    marks = data.get('landmarks', {})
    points = np.asarray([marks.get(key) for key in KEYS], dtype=float)
    if points.shape != (3, 2) or not np.isfinite(points).all() or (points < 0).any():
        raise ValueError('Expected three finite landmark pairs: left_eye, right_eye, nose.')
    if size is not None and (points >= size).any():
        raise ValueError('Portrait landmarks must lie inside the artwork.')
    if points[0, 0] >= points[1, 0]:
        raise ValueError('Eye order must be left to right as seen by the viewer.')
    return points


def eye_frame(eyes):
    """A similarity transform. One interocular distance is one unit on both axes."""
    dx, dy = eyes[1]-eyes[0]
    return np.array([[dx, dy], [-dy, dx]])


def transfer(points, source, target):
    return (points-source.mean(0)) @ np.linalg.inv(eye_frame(source)) @ eye_frame(target) + target.mean(0)


def targets(annotation):
    if annotation is None:
        return np.vstack((EYES, [.5, .64]))
    marks = landmarks(annotation)
    nose = transfer(marks[2], marks[:2], EYES)
    if not (.30 < nose[0] < .70 and .45 < nose[1] < .78):
        raise ValueError('Check eye and nose positions. Use a nearly frontal reference.')
    return np.vstack((EYES, nose))


def panel_frame(part, face):
    ids = part.faces[face]
    paper = np.array([part.flat[face][v] for v in ids])
    xyz = part.vertices[ids]
    # Map model right and down onto the unfolded panel, independent of page rotation.
    basis = np.linalg.pinv(xyz[1:3]-xyz[0]) @ (paper[1:3]-paper[0])
    right = basis[0]/np.linalg.norm(basis[0])
    down = np.array([-right[1], right[0]])
    if down @ basis[2] > 0:
        down *= -1
    axes = np.column_stack((right, down))
    projected = paper @ axes
    span = np.ptp(projected, axis=0).max()
    center = (projected.min(0)+projected.max(0))/2
    return axes/span, .5-center/span


def guide(part, face, points, work):
    matrix, offset = panel_frame(part, face)
    polygon = np.array([part.flat[face][v] for v in part.faces[face]]) @ matrix + offset
    if not all(Polygon(polygon).buffer(-.06).contains(Point(p)) for p in points):
        raise ValueError('Portrait landmarks too close to a fold. Check the reference.')
    side = 1024
    image = Image.new('RGB', (side, side), '#f6f3ec')
    draw = ImageDraw.Draw(image)
    draw.polygon(list(map(tuple, polygon*side)), fill='#e1ede9', outline='#396764', width=4)
    draw.text((side/2, 44), 'CROWN   /   PAINT FUR TO ALL FOUR EDGES', anchor='mm',
              font_size=23, fill='#244643')
    draw.text((side/2, 980), 'CHIN   /   NO EARS OR BACKGROUND', anchor='mm',
              font_size=23, fill='#244643')
    for point, label in zip(points*side, ('LEFT EYE', 'RIGHT EYE', 'NOSE')):
        x, y = point
        draw.ellipse((x-11, y-11, x+11, y+11), fill='#a54329')
        draw.text((x, y+36), label, anchor='mm', font_size=18, fill='#244643')
    image.save(work/'portrait-guide.png')
    data = dict(size=[side, side], landmarks=dict(zip(KEYS, (points*side-.5).tolist())))
    (work/'portrait-guide.json').write_text(json.dumps(data, indent=2), encoding='utf-8')


class Portrait:
    def __init__(self, part, face, work, path, annotation=None, *, density=10):
        with Image.open(path) as source:
            art = ImageOps.exif_transpose(source)
            if art.width != art.height:
                raise ValueError('Use a square painted portrait with fur covering the whole canvas.')
            if art.convert('RGBA').getchannel('A').getextrema()[0] != 255:
                raise ValueError('Paint the portrait to the edges without transparency.')
            art = art.convert('RGB')
        self.matrix, self.offset = panel_frame(part, face)
        self.source_eyes = EYES
        self.check = None
        if annotation is not None:
            marks = (landmarks(annotation, art.width)+.5)/art.width
            self.source_eyes = marks[:2]
            if np.linalg.norm(marks[1]-marks[0]) < .15:
                raise ValueError('Paint a close-up portrait with clearly separated eyes.')
            guide_path = work/'portrait-guide.json'
            if not guide_path.is_file():
                raise ValueError('Prepare a new portrait guide before using portrait annotations.')
            expected = (landmarks(guide_path, 1024)+.5)/1024
            actual = transfer(marks[2], self.source_eyes, EYES)
            if actual[1] <= EYES[0, 1]:
                raise ValueError('The nose must lie below the eyes in the portrait.')
            error = float(np.linalg.norm(actual-expected[2]) / np.linalg.norm(EYES[1]-EYES[0]))
            self.check = dict(nose_offset_in_eye_spans=round(error, 4), review=error > .10)
        # Prefilter fine hairs at the baked texture density before rotating.
        scale = np.linalg.norm(self.source_eyes[1]-self.source_eyes[0]) / np.linalg.norm(EYES[1]-EYES[0])
        self.side = min(art.width, int(np.ceil(density / (scale*np.linalg.norm(self.matrix[0])))))
        self.pixels = np.asarray(art.resize((self.side, self.side), Image.Resampling.LANCZOS))

    def blend(self, points, distance, base):
        uv = points @ self.matrix + self.offset
        uv = transfer(uv, EYES, self.source_eyes)
        # Fade before the cut and at the artwork boundary. Shared seams still
        # use exactly the original head atlas, including at bevelled corners.
        margin = np.minimum(uv, 1-uv).min(axis=1)
        t = np.clip(np.minimum((distance-.6)/3.4, margin/.055), 0, 1)
        rgb = image_samples(self.pixels, uv*self.side-.5)
        return base + (rgb.astype(float)-base)*(t*t*(3-2*t))[:, None]
