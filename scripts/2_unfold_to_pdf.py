"""Развёртка замкнутого треугольного OBJ (единица = 1 мм) на листы A4.

python scripts/2_unfold_to_pdf.py [lowpoly_cat.obj] [-o cat_papercraft.pdf]
Печатайте все страницы в масштабе 100%. Склейте рёбра с одинаковым номером.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import atan2, ceil, degrees
from pathlib import Path
from tempfile import NamedTemporaryFile

import networkx as nx
import numpy as np
from rectpack import newPacker
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.strtree import STRtree
import trimesh


PAGE = (210, 297)
MARGIN, FOOTER, GAP, INSET = 15, 8, 3, 0.25  # millimetres
WIDTH = PAGE[0] - 2 * MARGIN
HEIGHT = PAGE[1] - 2 * MARGIN - FOOTER
EPS = 1e-7
Edge = tuple[int, int]
Triangle = dict[int, np.ndarray]  # counterclockwise, keyed by original vertex


def length(vector):
    return float(np.linalg.norm(vector))


def left(unit):
    return np.array([-unit[1], unit[0]])


def edges(triangle):
    a, b, c = triangle
    return ((a, b), (b, c), (c, a))


def key(a, b):
    return (min(a, b), max(a, b))


def combined(first, second):
    if first is None:
        return second
    return (min(first[0], second[0]), min(first[1], second[1]),
            max(first[2], second[2]), max(first[3], second[3]))


def size(bounds):
    return (bounds[2] - bounds[0] + 2 * INSET,
            bounds[3] - bounds[1] + 2 * INSET)


def fits(bounds):
    w, h = size(bounds)
    return (w <= WIDTH and h <= HEIGHT) or (h <= WIDTH and w <= HEIGHT)


def conflicts(polygon, other, allow_edge=False):
    """Point contacts are fine. Only a designated hinge may share a segment."""
    if not polygon.intersects(other):
        return False
    overlap = polygon.intersection(other)
    if overlap.area > EPS:
        return True
    return not allow_edge and overlap.length > 1e-5


def load_model(path):
    if not path.is_file():
        raise ValueError(f"OBJ-файл не найден: {path}")
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("В OBJ нет треугольников.")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Координаты вершин должны быть конечными.")
    # UV/normal seams in OBJ may store several copies of the same vertex.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if np.any(mesh.area_faces <= EPS) or not mesh.unique_faces().all():
        raise ValueError("В модели есть вырожденные или повторяющиеся грани.")
    if not mesh.is_watertight:
        raise ValueError("Нужен замкнутый меш: каждому ребру должны принадлежать две грани.")
    if not mesh.is_winding_consistent:
        mesh.fix_normals(multibody=True)
    if not mesh.is_winding_consistent:
        raise ValueError("Не удалось согласовать ориентацию граней.")
    return mesh


def topology(mesh):
    sides = defaultdict(list)
    for face, vertices in enumerate(mesh.faces.tolist()):
        for a, b in edges(vertices):
            sides[key(a, b)].append(face)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(mesh.faces)))
    for edge, (f, g) in sorted(sides.items()):
        # Prefer coplanar faces, then shallow folds and long hinges.
        alignment = np.clip(mesh.face_normals[f] @ mesh.face_normals[g], -1, 1)
        span = length(mesh.vertices[edge[1]] - mesh.vertices[edge[0]])
        graph.add_edge(f, g, edge=edge, weight=1 - alignment + 0.01 / (1 + span))
    return sides, nx.minimum_spanning_tree(graph)


def flatten(mesh, face, hinge=None, parent=None):
    vertices = mesh.faces[face].tolist()
    pairs = edges(vertices)
    if hinge is None:
        a, b = max(pairs, key=lambda e: length(mesh.vertices[e[1]] - mesh.vertices[e[0]]))
        p = np.zeros(2)
        q = np.array([length(mesh.vertices[b] - mesh.vertices[a]), 0.0])
    else:
        a, b = next((a, b) for a, b in pairs if key(a, b) == hinge)
        p, q = parent[a], parent[b]
    c = next(i for i in vertices if i not in (a, b))
    baseline = mesh.vertices[b] - mesh.vertices[a]
    axis = baseline / length(baseline)
    delta = mesh.vertices[c] - mesh.vertices[a]
    unit = (q - p) / length(q - p)
    tip = p + (delta @ axis) * unit + length(np.cross(axis, delta)) * left(unit)
    return {a: p, b: q, c: tip}


@dataclass
class Label:
    text: str
    center: np.ndarray
    angle: float
    points: float
    box: Polygon
    leader: LineString | None = None


@dataclass
class Island:
    triangles: dict[int, Triangle] = field(default_factory=dict)
    polygons: dict[int, Polygon] = field(default_factory=dict)
    tabs: dict[tuple[int, Edge], Polygon] = field(default_factory=dict)
    labels: list[Label] = field(default_factory=list)
    bounds: tuple | None = None
    layout_bounds: tuple | None = None
    layout_angle: float = 0

    def add(self, face, triangle, polygon):
        self.triangles[face] = triangle
        self.polygons[face] = polygon
        self.bounds = combined(self.bounds, polygon.bounds)


def unfold(mesh, forest):
    """Drop a colliding/oversized hinge and continue its subtree from a fresh root."""
    islands, owners, hinges = [], {}, set()
    for component in nx.connected_components(forest):
        root = max(sorted(component), key=lambda f: mesh.area_faces[f])
        queue = [(None, root)]
        for parent, face in queue:
            island = None
            if parent is not None:
                edge = forest[parent][face]["edge"]
                island = owners[parent]
                tri = flatten(mesh, face, edge, island.triangles[parent])
                polygon = Polygon(list(tri.values()))
                if (fits(combined(island.bounds, polygon.bounds))
                        and not any(conflicts(polygon, other, f == parent)
                                    for f, other in island.polygons.items())):
                    hinges.add(edge)
                else:
                    island = None
            if island is None:
                tri = flatten(mesh, face)
                polygon = Polygon(list(tri.values()))
                if not fits(polygon.bounds):
                    raise ValueError(f"Грань {face + 1} слишком велика для листа A4 в масштабе 1:1.")
                island = Island()
                islands.append(island)
            island.add(face, tri, polygon)
            owners[face] = island
            queue.extend((face, child) for child in sorted(forest[face]) if child != parent)
    return islands, owners, hinges


def frame(triangle, edge):
    a, b = next((a, b) for a, b in edges(triangle) if key(a, b) == edge)
    p, q = triangle[a], triangle[b]
    unit = (q - p) / length(q - p)
    return p, q, unit, left(unit)  # left points into the face


def add_tab(edge, pair, owners, depth):
    # Try both sides at each depth before narrowing a tab. Taper short edges.
    for factor in (1, 0.8, 0.6, 0.4, 0.2):
        for face in pair:
            island = owners[face]
            p, q, unit, inward = frame(island.triangles[face], edge)
            span = length(q - p)
            h = min(depth, 0.65 * span) * factor
            bevel = min(0.28 * span, 0.65 * h)
            tab = Polygon([p, q, q - bevel * unit - h * inward,
                           p + bevel * unit - h * inward])
            bounds = combined(island.bounds, tab.bounds)
            if (fits(bounds)
                    and not any(conflicts(tab, other) for f, other in island.polygons.items() if f != face)
                    and not any(conflicts(tab, other) for other in island.tabs.values())):
                island.tabs[face, edge] = tab
                island.bounds = bounds
                return True
    return False


def label_box(text, center, unit, points):
    normal = left(unit)
    half_w = stringWidth(text, "Helvetica", points) / mm / 2 + 0.23
    half_h = points / mm * 0.42 + 0.17
    return Polygon([center + i * half_w * unit + j * half_h * normal
                    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def clear_of_labels(island, geometry):
    return all(not geometry.intersects(label.box)
               and (label.leader is None or not geometry.intersects(label.leader))
               for label in island.labels)


def add_label(island, face, edge, number, index):
    text = str(number)
    p, q, unit, inward = frame(island.triangles[face], edge)
    tab = island.tabs.get((face, edge))
    region = tab if tab is not None else island.polygons[face]
    normal = -inward if tab is not None else inward
    angle = (degrees(atan2(unit[1], unit[0])) + 90) % 180 - 90
    for points in (7, 6, 5):
        for offset in (1.6, 2.5, 3.5):
            for fraction in (0.5, 0.35, 0.65):
                center = p + fraction * (q - p) + offset * normal
                box = label_box(text, center, unit, points)
                if region.covers(box) and clear_of_labels(island, box):
                    island.labels.append(Label(text, center, angle, points, box))
                    return True

    # For tiny triangles put a readable horizontal number in free paper space.
    # The fine leader starts at the midpoint and may pass through its own tab.
    mid = (p + q) / 2
    horizontal = np.array([1., 0.])
    for distance in (4, 7, 11, 16, 23):
        for slope in (0, -0.6, 0.6, -1.4, 1.4):
            center = mid + distance * (-inward + slope * unit)
            box = label_box(text, center, horizontal, 6)
            bounds = combined(island.bounds, box.bounds)
            if not fits(bounds) or len(index.query(box, predicate="intersects")):
                continue
            if not clear_of_labels(island, box):
                continue
            anchor = LineString([mid, center]).intersection(box.boundary)
            line = LineString([mid, anchor.coords[0]])
            # Ignore numerical contacts at the origin of the leader.
            probe = LineString([line.interpolate(1e-5), anchor.coords[0]])
            if any(index.geometries[i] is not tab for i in index.query(probe, predicate="intersects")):
                continue
            if clear_of_labels(island, line):
                island.labels.append(Label(text, center, 0, 6, box, line))
                island.bounds = bounds
                return True
    return False


def split_crowded(forest, islands, failures):
    """Cut one hinge per crowded island, favouring cuts that free several seams."""
    for island in islands:
        faces = island.triangles
        trouble = [pair for pair in failures if any(f in faces for f in pair)]
        if len(faces) < 2 or not trouble:
            continue
        tree = forest.subgraph(faces)
        votes = Counter()
        for pair in trouble:
            if len(pair) == 2 and all(f in faces for f in pair):
                path = nx.shortest_path(tree, *pair)
                votes.update(key(a, b) for a, b in zip(path, path[1:]))
            else:
                for f in pair:
                    if f in faces:
                        votes.update(key(f, g) for g in tree[f])
        # Among equally effective cuts favour two usable pieces over a single face.
        root = next(iter(faces))
        counts = dict.fromkeys(faces, 1)
        ranks = {}
        for a, b in reversed(list(nx.bfs_edges(tree, root))):
            counts[a] += counts[b]
            ranks[a, b] = votes[key(a, b)], min(counts[b], len(faces) - counts[b])
        forest.remove_edge(*max(ranks, key=ranks.get))


def prepare(mesh, depth):
    sides, forest = topology(mesh)
    while True:
        islands, owners, hinges = unfold(mesh, forest)
        seams = [edge for edge in sorted(sides) if edge not in hinges]
        failures = []
        for edge in seams:
            if not add_tab(edge, sides[edge], owners, depth):
                failures.append(sides[edge])
        if not failures:
            indexes = {id(s): STRtree([*s.polygons.values(), *s.tabs.values()]) for s in islands}
            for number, edge in enumerate(seams, start=1):
                for face in sides[edge]:
                    island = owners[face]
                    if not add_label(island, face, edge, number, indexes[id(island)]):
                        failures.append([face])
        if not failures:
            folds = {e for e in hinges if
                     length(mesh.face_normals[sides[e][0]] - mesh.face_normals[sides[e][1]]) > 1e-6}
            return islands, hinges, folds
        # Keep cuts already required by collisions and the sheet size.
        forest.remove_edges_from([pair for edge, pair in sides.items()
                                  if edge not in hinges and forest.has_edge(*pair)])
        before = forest.number_of_edges()
        split_crowded(forest, islands, failures)
        if forest.number_of_edges() == before:
            raise ValueError("Для клапана или номера недостаточно места даже на отдельной детали "
                             f"(грань {failures[0][0] + 1}). Проверьте размер и детализацию модели.")


def orient_for_packing(island):
    shapes = [*island.polygons.values(), *island.tabs.values(), *(label.box for label in island.labels)]
    points = np.concatenate([shape.exterior.coords for shape in shapes])
    hull = np.asarray(MultiPoint(points).convex_hull.exterior.coords)
    best = np.prod(size(island.bounds))
    for vx, vy in np.diff(hull, axis=0):
        angle = -np.arctan2(vy, vx)
        co, si = np.cos(angle), np.sin(angle)
        rotated = hull @ np.array([[co, si], [-si, co]])
        bounds = (*rotated.min(axis=0), *rotated.max(axis=0))
        area = np.prod(size(bounds))
        if fits(bounds) and area < best - 1e-6:
            best = area
            island.layout_bounds = bounds
            island.layout_angle = degrees(angle)


def pack(islands):
    # rectpack uses integer micrometres. Round outwards to preserve clearance.
    packer = newPacker(rotation=True)
    widths = {}
    for i, island in enumerate(islands):
        w, h = (ceil(v * 1000) + GAP * 1000 for v in size(island.layout_bounds or island.bounds))
        packer.add_rect(w, h, rid=i)
        widths[i] = w
    packer.add_bin((WIDTH + GAP) * 1000, (HEIGHT + GAP) * 1000, count=len(islands))
    packer.pack()
    placements = packer.rect_list()
    if len(placements) != len(islands):
        raise ValueError("Не все детали поместились на листах A4.")
    pages = defaultdict(list)
    for page, x, y, w, _, i in placements:
        pages[page].append((islands[i], MARGIN + x / 1000, MARGIN + FOOTER + y / 1000,
                            w != widths[i]))
    return [pages[i] for i in sorted(pages)]


def stroke(pdf, points):
    path = pdf.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    pdf.drawPath(path)


def draw_island(pdf, island, hinges, creases, x, y, rotated, texture=None, separate_key=False):
    pdf.saveState()
    x0, y0, x1, y1 = island.layout_bounds or island.bounds
    pdf.translate(x + INSET, y + INSET)
    if rotated:
        pdf.translate(y1 - y0, 0)
        pdf.rotate(90)
    pdf.translate(-x0, -y0)
    pdf.rotate(island.layout_angle)
    if texture is not None:
        for face, triangle in island.triangles.items():
            texture.draw_face(pdf, face, triangle)
    folds, cuts, drawn = [], [], set()
    for face, triangle in island.triangles.items():
        for a, b in edges(triangle):
            edge = key(a, b)
            line = [triangle[a], triangle[b]]
            tab = island.tabs.get((face, edge))
            if edge in hinges:
                if edge in creases and edge not in drawn:
                    folds.append(line)
                    drawn.add(edge)
            elif tab is not None:
                folds.append(line)
                # Exterior coords: base start, base end, tips, base start.
                cuts.append(list(tab.exterior.coords)[1:])
            else:
                cuts.append(line)
    if texture is not None:
        pdf.setStrokeGray(0.92)
        pdf.setLineWidth(0.32)
        for line in cuts:
            stroke(pdf, line)
        pdf.setDash([1.4, 0.85])
        for line in folds:
            stroke(pdf, line)
        pdf.setDash()
    pdf.setLineWidth(0.20)
    pdf.setStrokeGray(0.08)
    for line in cuts:
        stroke(pdf, line)
    pdf.setStrokeGray(0.40)
    pdf.setLineWidth(0.15)
    pdf.setDash([1.4, 0.85])
    for line in folds:
        stroke(pdf, line)
    pdf.setDash()
    pdf.setLineWidth(0.10)
    for label in island.labels:
        on_photo = texture is not None and any(p.covers(label.box) for p in island.polygons.values())
        if on_photo and separate_key:
            continue
        if label.leader is not None:
            stroke(pdf, list(label.leader.coords))
        pdf.saveState()
        pdf.translate(*label.center)
        layout_angle = island.layout_angle + (90 if rotated else 0)
        angle = (label.angle + layout_angle + 90) % 180 - 90 - layout_angle
        pdf.rotate(angle)
        if on_photo:
            w = stringWidth(label.text, "Helvetica", label.points) / mm
            pdf.setFillGray(1)
            pdf.rect(-w/2-0.15, -0.40*label.points/mm, w+0.3, 0.80*label.points/mm, stroke=0, fill=1)
            pdf.setFillGray(0)
        pdf.setFont("Helvetica", label.points / mm)
        pdf.drawCentredString(0, -0.35 * label.points / mm, label.text)
        pdf.restoreState()
    pdf.restoreState()


def write_pdf(output, pages, hinges, creases, texture=None, separate_key=False):
    # Finish a temporary PDF first so a failure preserves any previous result.
    with NamedTemporaryFile(dir=output.parent, suffix=".pdf", delete=False) as stream:
        temp = Path(stream.name)
    try:
        pdf = Canvas(str(temp), pagesize=(PAGE[0] * mm, PAGE[1] * mm), pageCompression=1)
        pdf.setTitle("Papercraft | A4 | 1:1")
        for page_no, placements in enumerate(pages, 1):
            pdf.scale(mm, mm)
            for island, x, y, rotated in placements:
                draw_island(pdf, island, hinges, creases, x, y, rotated, texture, separate_key)
            y = MARGIN + 2
            pdf.setFont("Helvetica", 7 / mm)
            pdf.setLineWidth(0.2)
            pdf.line(MARGIN + INSET, y, 24, y)
            pdf.drawString(26, y - 0.8, "CUT")
            pdf.setDash([1.4, 0.85])
            pdf.line(39, y, 48, y)
            pdf.setDash()
            pdf.drawString(50, y - 0.8, "FOLD")
            pdf.line(75, y, 95, y)
            for x in (75, 95):
                pdf.line(x, y - 1, x, y + 1)
            pdf.drawString(98, y - 0.8, "20 mm   /   Print at 100%")
            pdf.drawRightString(PAGE[0] - MARGIN - INSET, y - 0.8, f"{page_no} / {len(pages)}")
            pdf.showPage()
        pdf.save()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def main():
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform == "win32" and not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="OBJ в мм (по умолчанию lowpoly_cat.obj)")
    parser.add_argument("--photo", type=Path, help="фронтальная фотография кота (JPEG/PNG)")
    parser.add_argument("--registration", type=Path, help="JSON с метками фото для встроенного кота")
    parser.add_argument("--preview", type=Path, help="сохранить PNG собранной модели с трёх сторон")
    parser.add_argument("--assembly", type=Path, help="отдельная PDF-схема с номерами для цветных деталей")
    parser.add_argument("-o", "--output", type=Path, default=Path("cat_papercraft.pdf"))
    parser.add_argument("--tab-width", type=float, default=6, help="глубина клапана в мм (по умолчанию 6)")
    args = parser.parse_args()
    if not np.isfinite(args.tab_width) or args.tab_width <= 0:
        parser.error("--tab-width должен быть положительным конечным числом.")
    if not args.photo:
        if args.registration or args.preview or args.assembly:
            parser.error("Для --registration, --preview и --assembly требуется --photo.")
        args.input = args.input or Path("lowpoly_cat.obj")
    if args.registration and args.input:
        parser.error("Именованные метки привязаны к встроенной модели. Опустите путь OBJ.")
    paths = [p.resolve() for p in (args.input, args.photo, args.registration, args.output,
                                   args.preview, args.assembly) if p]
    if len(set(paths)) != len(paths):
        parser.error("Пути входных и выходных файлов должны различаться.")
    try:
        texture = None
        anchors = {}
        if args.input:
            mesh = load_model(args.input)
        else:
            from cat_template import cat_template
            mesh, anchors = cat_template()
        if args.photo:
            from photo_texture import PhotoTexture
            texture = PhotoTexture(mesh, anchors, args.photo, args.registration)
        islands, hinges, creases = prepare(mesh, args.tab_width)
        if texture is not None:
            for island in islands:
                orient_for_packing(island)
        pages = pack(islands)
        write_pdf(args.output, pages, hinges, creases, texture, bool(args.assembly))
        if args.assembly:
            write_pdf(args.assembly, pages, hinges, creases)
        if args.preview:
            texture.preview(args.preview)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    seams = sum(len(s.tabs) for s in islands)
    print(f"{args.output}: граней {len(mesh.faces)}, деталей {len(islands)}, "
          f"пар для склейки {seams}, листов A4 {len(pages)}.")


if __name__ == "__main__":
    main()
