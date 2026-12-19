"""Compare exposed fur around the actual glue patches of the assembled cat."""

import json

import numpy as np
from PIL import Image, ImageDraw
from shapely import contains_xy
from shapely.geometry import Polygon

import reference_cat as base
from photo_texture import image_samples


SAMPLES = 101
OFFSETS = np.r_[.01, np.arange(.05, 2, .1)]  # Include the narrow slivers beside the paws.
BAND_MM = .6
REVIEW_P95 = 50


def contact_loop(part, face, patch, right, up):
    """Lift the PDF diagram back onto the support plane, including its slope."""
    axes = np.array([right, up])
    camera = np.cross(right, up)
    a, b, c = part.vertices[part.faces[face][:3]]
    normal = np.cross(b-a, c-a)
    projected = np.asarray(patch.exterior.coords) @ axes
    heights = (a-projected) @ normal / (camera @ normal)
    return projected + heights[:, None]*camera


def exposed_face(part, contact, a, b):
    """At a rim use the neighbouring face. Inside a panel use the panel itself."""
    for i, j in base.face_edges(part.faces[contact]):
        start, end = part.vertices[[i, j]]
        direction = (end-start) / np.linalg.norm(end-start)
        if np.max(np.linalg.norm(np.cross([a-start, b-start], direction), axis=1)) < 1e-6:
            faces = base.topology(part)[tuple(sorted((i, j)))]
            return next(f for f in faces if f != contact)
    return contact


def sample_strip(texture, component, contact, a, b, centre):
    """Map identical world endpoints to each baked face, then sample away from glue."""
    part = texture.parts[component]
    face = exposed_face(part, contact, a, b)
    image, lo, hi, panel = texture.face_map(component, face)
    xyz = part.vertices[part.faces[face][:3]]
    transform = np.linalg.pinv(xyz[1:]-xyz[0]) @ (panel[1:3]-panel[0])
    p, q = panel[0] + (np.array([a, b])-xyz[0]) @ transform
    direction = np.array([p[1]-q[1], q[0]-p[0]])
    direction /= np.linalg.norm(direction)
    if face == contact:
        # The other part ends here. The rest of this glue panel is exposed.
        outside = p - (panel[0] + (centre-xyz[0]) @ transform)
    else:
        outside = panel.mean(axis=0) - p
    if direction @ outside < 0:
        direction *= -1
    points = np.linspace(p, q, SAMPLES)[None, :, :] + OFFSETS[:, None, None]*direction
    valid = contains_xy(Polygon(panel).buffer(1e-6), points[..., 0], points[..., 1])
    uv = (points.reshape(-1, 2)-lo)/(hi-lo)
    uv[:, 1] = 1-uv[:, 1]
    pixels = image_samples(np.asarray(image), uv*image.size-.5).reshape(*valid.shape, 3)
    pixels[~valid] = [226, 230, 230]
    return face, pixels, valid


def compare_segment(texture, components, contacts, a, b, centre):
    strips = [sample_strip(texture, c, f, a, b, centre) for c, f in zip(components, contacts)]
    (first, top, mask_top), (second, bottom, mask_bottom) = strips
    # Narrow the band near corners and partial overlaps. Only compare paired
    # samples at the same distance, excluding padding on either side.
    paired = mask_top & mask_bottom & (OFFSETS[:, None] < BAND_MM)
    counts = paired.sum(axis=0)
    valid = counts > 0
    delta = (top.astype(float) - bottom) * paired[..., None]
    contrast = np.abs(delta).mean(axis=2).sum(axis=0)[valid] / counts[valid]
    profile = delta.sum(axis=0) / counts.clip(1)[:, None]
    score = round(float(np.percentile(contrast, 95)), 2) if valid.any() else None
    row = dict(faces=[first, second], endpoints_mm=np.round([a, b], 6).tolist(),
               samples=int(valid.sum()), p95_rgb=score, review=score is None or score > REVIEW_P95)
    return row, Image.fromarray(np.vstack((top[::-1], bottom))), profile


def measure_joints(texture):
    """Audit the eight intended joints independently, including partial overlaps."""
    parts = texture.parts
    rows = []
    strips = []
    profiles = []
    for _, _, parent, children, right, up in base.assembly_specs():
        for child in children:
            row = dict(parts=[parent, child], segments=[], review=True)
            rows.append(row)
            strips.append([])
            profiles.append([])
            geometry = base.joint_geometry(parts, parent, [child], right, up)
            if geometry is None:
                row['status'] = 'no_contact'
                continue
            _, support_face, patches = geometry
            patch, child_face = patches[child]
            components = (parent-1, child-1)
            loop = contact_loop(parts[parent-1], support_face, patch, right, up)
            centre = loop[:-1].mean(axis=0)
            for a, b in zip(loop, loop[1:]):
                if np.linalg.norm(a-b) < 1e-6:
                    continue
                segment, strip, profile = compare_segment(texture, components, (support_face, child_face),
                                                          a, b, centre)
                row['segments'].append(segment)
                strips[-1].append(strip)
                profiles[-1].append(profile)
            segments = row['segments']
            complete = bool(segments) and all(s['samples'] for s in segments)
            row['status'] = 'checked' if complete else 'incomplete'
            row['review'] = not complete or any(s['review'] for s in segments)
    return rows, strips, profiles


def check_joints(texture, output, labels, *, before=None):
    rows, strips, _ = measure_joints(texture)
    if before is not None:
        for original, row in zip(before, rows, strict=True):
            for old, new in zip(original['segments'], row['segments'], strict=True):
                new['before_p95_rgb'] = old['p95_rgb']
                new['blend'] = old['blend']
    report = dict(review_above_p95=REVIEW_P95, samples_per_segment=SAMPLES, band_mm=BAND_MM,
                  auto_blend=before is not None, review_count=sum(row['review'] for row in rows), joints=rows)
    (output/'joint-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    draw_report(output/'joint-check.png', rows, strips, labels)
    if report['review_count']:
        print(f"Assembly joints to inspect in joint-check.json and joint-check.png: {report['review_count']}")
    return report


def draw_report(path, rows, strips, labels):
    ink, muted, alert = '#193845', '#48616b', '#a03916'
    sheet = Image.new('RGB', (1140, 96+116*len(rows)), '#f7f5ef')
    pen = ImageDraw.Draw(sheet)
    pen.text((24, 14), 'Assembly joints   /   visible fur around each glue patch', fill=ink, font_size=24)
    pen.text((24, 50), 'Top and bottom follow the part order. Each column shows two face IDs and RGB P95. '
             f'Check values above {REVIEW_P95} or missing samples.', fill=muted, font_size=15)
    for index, (row, images) in enumerate(zip(rows, strips)):
        y = 86+116*index
        for j, part in enumerate(row['parts']):
            pen.text((24, y+12+j*23), f'{part}   {labels[part-1]}', fill=ink, font_size=16)
        if row['status'] != 'checked':
            pen.text((24, y+63), row['status'].replace('_', ' ').upper(), fill=alert, font_size=14)
        elif row['review']:
            pen.text((24, y+63), 'REVIEW', fill=alert, font_size=14)
        for i, (segment, image) in enumerate(zip(row['segments'], images)):
            width = 882//len(images)
            x = 230+i*width
            sheet.paste(image.resize((width-8, 68), Image.Resampling.BILINEAR), (x, y))
            color = alert if segment['review'] else muted
            pen.polygon([(x, y+34), (x-5, y+30), (x-5, y+38)], fill=color)
            f, g = segment['faces']
            score = segment['p95_rgb']
            value = 'N/A' if score is None else f'{score:.1f}'
            if segment.get('blend') == 'applied':
                value = f"{segment['before_p95_rgb']:.1f} > {value}"
            pen.text((x, y+72), f'{f} / {g}    P95 {value}', fill=color, font_size=14)
    sheet.save(path)
