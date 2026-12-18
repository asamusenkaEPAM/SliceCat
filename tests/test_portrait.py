"""Portrait registration, optional artwork and anatomical guide checks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'skills/slicecat/scripts'))
import painted_net as painted
import portrait


class PortraitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        painted.save_snapshot(painted.BUNDLED_TEMPLATE, cls.root/'baseline')
        cls.parts, cls.snapshot = painted.load_snapshot(cls.root/'baseline')
        cls.head = cls.parts[0]
        cls.face = painted.primary_face(cls.head, 0)
        cls.art = cls.root/'portrait.png'
        Image.new('RGB', (1024, 1024), (115, 84, 56)).save(cls.art)

    def annotation(self, points):
        path = self.root/'annotation.json'
        path.write_text(json.dumps({'landmarks': dict(zip(portrait.KEYS, points))}), encoding='utf-8')
        return path

    def test_similarity_keeps_angle_and_relative_nose_position(self):
        points = np.array([[120., 180.], [220., 200.], [144., 240.]])
        expected = portrait.transfer(points, points[:2], portrait.EYES)
        actual = portrait.targets(self.annotation(points.tolist()))
        np.testing.assert_allclose(actual, expected)
        self.assertLess(actual[2, 0], .5)
        np.testing.assert_allclose(portrait.transfer(actual, portrait.EYES, points[:2]), points)

    def test_invalid_reference_landmarks(self):
        for data in ([], [[200, 10], [100, 10], [150, 90]], [[10, 10], [20, 10], [15, 2]]):
            with self.assertRaises(ValueError):
                portrait.targets(self.annotation(data))

    def test_panel_is_upright_and_unmirrored(self):
        matrix, offset = portrait.panel_frame(self.head, self.face)
        ids = self.head.faces[self.face]
        paper = np.array([self.head.flat[self.face][v] for v in ids])
        uv = paper @ matrix + offset
        xyz = self.head.vertices[ids]
        self.assertGreater(np.corrcoef(xyz[:, 0], uv[:, 0])[0, 1], .999)
        self.assertLess(np.corrcoef(xyz[:, 2], uv[:, 1])[0, 1], -.999)
        np.testing.assert_allclose(np.linalg.norm(matrix[0]), np.linalg.norm(matrix[1]))

    def test_portrait_changes_interior_but_not_cut_or_fold_colours(self):
        drawing = portrait.Portrait(self.head, self.face, self.root, self.art)
        coords = np.array(list(self.head.flat[self.face].values()))
        points = np.vstack((coords.mean(axis=0), coords))
        base = np.full((len(points), 3), 32.)
        distance = np.zeros(len(points))
        distance[0] = 12
        rgb = drawing.blend(points, distance, base)
        np.testing.assert_allclose(rgb[0], [115, 84, 56])
        np.testing.assert_array_equal(rgb[1:], base[1:])
        with self.assertRaisesRegex(ValueError, 'protected'):
            painted.PaintedTexture(self.parts, self.snapshot, self.root, portrait_path=self.art)

    def test_nose_review_and_bad_artwork(self):
        portrait.guide(self.head, self.face, portrait.targets(None), self.root)
        path = self.root/'portrait-guide.json'
        exact = portrait.Portrait(self.head, self.face, self.root, self.art, path)
        self.assertEqual(exact.check, {'nose_offset_in_eye_spans': 0., 'review': False})
        shifted = self.annotation([[310, 415], [715, 415], [595, 660]])
        other = portrait.Portrait(self.head, self.face, self.root, self.art, shifted)
        self.assertTrue(other.check['review'])
        for shape, color in [((32, 24), 'white'), ((32, 32), (0, 0, 0, 0))]:
            path = self.root/'invalid.png'
            Image.new('RGBA', shape, color).save(path)
            with self.assertRaises(ValueError):
                portrait.Portrait(self.head, self.face, self.root, path)

    def test_anatomical_regions_are_unique(self):
        for c, part in enumerate(self.parts):
            primary = painted.primary_face(part, c)
            labels = [painted.face_label(c, f, part, primary) for f in range(len(part.faces))]
            required = [('L CHEEK', 'R CHEEK'), ('CHEST', 'L SIDE', 'R SIDE'),
                        ('INNER',), ('INNER',), ('PAW FRONT', 'OUT', 'IN'),
                        ('PAW FRONT', 'OUT', 'IN'), ('THIGH', 'BASE'), ('THIGH', 'BASE'),
                        ('TIP', 'BASE')][c]
            for label in required:
                self.assertEqual(labels.count(label), 1, (c, labels))
