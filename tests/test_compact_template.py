"""Verify the shipped compact geometry, labels and viewer snapshot."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'skills/slicecat/scripts'), str(ROOT / 'scripts')]
import painted_net as painted
import reference_cat as base
from grey_prototype import make_prototype


class CompactTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        painted.save_snapshot(painted.BUNDLED_TEMPLATE, cls.folder / 'baseline')
        cls.parts, cls.texture = painted.load_snapshot(cls.folder / 'baseline')

    def test_template_matches_generator_and_viewer(self):
        source = painted.BUNDLED_TEMPLATE
        expected, _ = make_prototype()
        self.assertEqual(len(self.parts), 9)
        for part, original in zip(self.parts, expected):
            np.testing.assert_allclose(part.vertices, original.vertices, atol=1e-8, rtol=0)
            self.assertEqual(part.faces, original.faces)
        placements = base.packing(self.parts)
        base.export_obj(self.folder / 'cat.obj', self.parts, placements)
        obj = (source / 'cat.obj').read_text()
        self.assertEqual(obj, (self.folder / 'cat.obj').read_text())
        html = (source / 'cat.html').read_text(encoding='utf-8')
        self.assertEqual(json.loads(re.search(r'const obj = (.*?);\n', html)[1]), obj)
        records = json.loads((source / 'cat.json').read_text(encoding='utf-8'))['faces']
        self.assertEqual(len(records), len(self.texture.records))
        layout = {i: (page+1, base.transform(self.parts[i], x, y, rot))
                  for page, x, y, i, rot in placements}
        for record in records:
            i, f = record['part']-1, record['face']
            part = self.parts[i]
            page, convert = layout[i]
            xy = np.array([part.flat[f][v] for v in part.faces[f]])
            self.assertEqual(page, record['page'])
            np.testing.assert_allclose(record['vertices_mm'], part.vertices[part.faces[f]], atol=1e-7)
            np.testing.assert_allclose(record['paper_mm'], convert(xy), atol=1e-7)
            np.testing.assert_allclose(self.texture.records[i, f]['xy'], xy, atol=1e-7)

    def test_solids_and_assembly_contacts(self):
        hulls = []
        for part in self.parts:
            mesh = base.mesh_for(part)
            hull = ConvexHull(part.vertices)
            self.assertTrue(mesh.is_volume)
            self.assertAlmostEqual(hull.volume, mesh.volume, places=4)
            hulls.append(hull.equations)
            for f, ids in enumerate(part.faces):
                xyz = part.vertices[ids]
                np.testing.assert_allclose((xyz-xyz[0]) @ painted.normal(part, f), 0, atol=1e-7)
                for a, b in base.face_edges(ids):
                    self.assertAlmostEqual(np.linalg.norm(part.vertices[a]-part.vertices[b]),
                                           np.linalg.norm(part.flat[f][a]-part.flat[f][b]), places=6)
        # A positive common inscribed radius means the two convex interiors overlap.
        contacts = set()
        for i, j in combinations(range(9), 2):
            planes = np.vstack((hulls[i], hulls[j]))
            result = linprog([0, 0, 0, -1], np.c_[planes[:, :3], np.ones(len(planes))],
                             -planes[:, 3], bounds=(None, None))
            self.assertTrue(result.success)
            self.assertLessEqual(result.x[3], 1e-6, (i+1, j+1))
            if abs(result.x[3]) < 1e-6:
                contacts.add((i+1, j+1))
        self.assertEqual(contacts, {(1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9)})
        # An entire glue face must lie flush and within its supporting panel.
        for parent, child in [(0, 2), (0, 3), (1, 8)]:
            part = self.parts[child]
            planes = hulls[parent]
            distances = part.vertices @ planes[:, :3].T + planes[:, 3]
            self.assertTrue(any(np.max(distances[ids]) < 1e-6 and
                                np.any(np.max(abs(distances[ids]), axis=0) < 1e-6)
                                for ids in part.faces))
        views = base.assembly_views(self.parts)
        self.assertEqual([list(view[3]) for view in views], [[5, 6], [7], [8], [2], [3, 4], [9]])
        for _, _, panel, patches in views:
            for patch in patches.values():
                self.assertTrue(panel.buffer(1e-6).covers(patch))
                self.assertGreater(patch.area, 50)
        self.assertLess(views[0][3][5].centroid.x, views[0][3][6].centroid.x)
        self.assertLess(views[5][3][9].centroid.x, views[5][2].centroid.x)

    def test_print_layout_and_seam_numbers(self):
        legacy = base.make_model()
        for part in legacy:
            base.unfold(part)
        self.assertFalse(base.assembly_views(legacy))
        for parts in (self.parts, legacy):
            pages = defaultdict(list)
            for page, x, y, i, rotated in base.packing(parts):
                part = parts[i]
                convert = base.transform(part, x, y, rotated)
                panels = [Polygon(convert(list(face.values()))) for face in part.flat.values()]
                panels.extend(Polygon(convert(tab)) for _, tab in part.tabs.values())
                for shape in panels:
                    self.assertTrue(box(15, 34, 195, 278).covers(shape))
                    self.assertTrue(all(shape.intersection(other).area < 1e-7 for other in pages[page]))
                    pages[page].append(shape)
                for colored in (True, False):
                    labels = base.net_labels(part, i+1, convert, colored)
                    expected = Counter({f'{i+1}.{n}': 1 if colored else 2 for n in part.seams.values()})
                    if not colored:
                        expected[str(i+1)] = 1
                    self.assertEqual(Counter(label.text for label in labels), expected)
                    for label in labels:
                        self.assertTrue(any(panel.covers(label.bounds) for panel in panels))
                    for a, b in combinations(labels, 2):
                        self.assertTrue(a.bounds.disjoint(b.bounds), (a.text, b.text))
