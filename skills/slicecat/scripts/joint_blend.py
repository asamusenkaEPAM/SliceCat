"""Match small coat shading differences on the attached side of a glue joint."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from color_reference import ReferenceTexture
from joint_check import REVIEW_P95, SAMPLES, measure_joints


WIDTH_MM = 1.6
MARKING_CONTRAST = 120
MAX_CHANNEL_SPREAD = 35
MAX_CHANGE = 72


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def has_marking(segment, profile):
    # Check individual columns too: a thin stripe can fall below P95.
    return ((segment['p95_rgb'] or 0) >= MARKING_CONTRAST
            or np.max(np.abs(profile).mean(axis=1)) >= MARKING_CONTRAST
            or np.max(np.ptp(profile, axis=1)) > MAX_CHANNEL_SPREAD)


def correction(segment, profile, protected, marked):
    """Keep distinct coat colours and sharp markings; follow local shading only."""
    score = segment['p95_rgb']
    if score is None or segment['samples'] < SAMPLES/2:
        return 'insufficient_samples', None
    if score <= REVIEW_P95:
        return 'within_threshold', None
    if protected:
        return 'protected', None
    if marked:
        return 'marking', None
    a, b = np.asarray(segment['endpoints_mm'])
    length = np.linalg.norm(b-a)
    # Smooth only along the join. Keep the original variations between hairs.
    shift = gaussian_filter1d(profile, .35*(SAMPLES-1)/length, axis=0, mode='nearest')
    shift = np.clip(.85*shift, -MAX_CHANGE, MAX_CHANGE)
    return 'applied', (a, b, shift)


def adjust_face(part, face, mapping, fields, inner):
    """Use one 3D colour adjustment on all faces meeting at an edge or vertex."""
    image, lo, hi, panel = mapping
    vertices = part.vertices[part.faces[face]]
    ends = np.vstack([field[:2] for field in fields])
    if (np.any(vertices.min(axis=0) > ends.max(axis=0)+WIDTH_MM)
            or np.any(vertices.max(axis=0) < ends.min(axis=0)-WIDTH_MM)):
        return mapping
    y, x = np.indices((image.height, image.width), dtype=float)
    uv = np.column_stack(((x.ravel()+.5)/image.width, 1-(y.ravel()+.5)/image.height))
    basis = np.linalg.solve(panel[1:3]-panel[0], vertices[1:3]-vertices[0])
    xyz = vertices[0] + (lo+uv*(hi-lo)-panel[0]) @ basis
    shifts = np.zeros_like(xyz)
    weights = np.zeros(len(xyz))
    for a, b, profile in fields:
        t = np.clip((xyz-a) @ (b-a) / np.dot(b-a, b-a), 0, 1)
        distance = np.linalg.norm(xyz-a-t[:, None]*(b-a), axis=1)
        inside = distance < WIDTH_MM
        weight = smoothstep((WIDTH_MM-distance[inside])/(WIDTH_MM-.35))
        values = np.column_stack([np.interp(t[inside], np.linspace(0, 1, SAMPLES), channel)
                                  for channel in profile.T])
        shifts[inside] += weight[:, None]*values
        weights[inside] += weight
    if not weights.any():
        return mapping
    shifts /= np.maximum(weights, 1)[:, None]
    if inner is not None:
        # Fade to zero before the pink ear panel, including its shared edges.
        u, v, w = part.vertices[part.faces[inner][:3]]
        normal = np.cross(v-u, w-u)
        distance = np.abs((xyz-u) @ normal)/np.linalg.norm(normal)
        shifts *= smoothstep((distance-.15)/.65)[:, None]
    pixels = np.asarray(image).reshape(-1, 3) + shifts
    result = np.clip(np.rint(pixels), 0, 255).astype('uint8').reshape(image.height, image.width, 3)
    return Image.fromarray(result), lo, hi, panel


class MatchedTexture(ReferenceTexture):
    """Share the original baked maps, retaining only corrected replacements."""

    def __init__(self, source):
        self.source = source
        self.parts = source.parts
        self.replacements = {}

    def face_map(self, component, face):
        key = component, face
        if key in self.replacements:
            return self.replacements[key]
        return self.source.face_map(component, face)


def match_joints(texture, inner_ears):
    before, _, profiles = measure_joints(texture)
    matched = MatchedTexture(texture)
    locked = {component for component, _ in texture.protected_faces}
    for row, curves in zip(before, profiles, strict=True):
        component = row['parts'][1]-1
        inner = inner_ears.get(component)
        fields = []
        # A correction at a corner also reaches its neighbour. Keep the
        # entire contact intact if any of its sides carries a distinct mark.
        marked = any(has_marking(s, c) for s, c in zip(row['segments'], curves, strict=True))
        for segment, curve in zip(row['segments'], curves, strict=True):
            protected = component in locked or inner == segment['faces'][1]
            segment['blend'], field = correction(segment, curve, protected, marked)
            if field is not None:
                fields.append(field)
        if fields:
            part = texture.parts[component]
            for face in range(len(part.faces)):
                if face != inner:
                    mapping = texture.face_map(component, face)
                    adjusted = adjust_face(part, face, mapping, fields, inner)
                    if adjusted is not mapping:
                        matched.replacements[component, face] = adjusted
    return matched, before
