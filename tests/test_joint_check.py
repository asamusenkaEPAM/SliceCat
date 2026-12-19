"""Check colour comparisons at the exposed perimeter of each glued contact."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'skills/slicecat/scripts'))
import joint_check
import painted_net
import reference_cat as base


class SolidTexture:
    def __init__(self, parts, colors=None):
        self.parts = parts
        self.colors = colors or {}

    def face_map(self, component, face):
        part = self.parts[component]
        panel = np.array([part.flat[face][v] for v in part.faces[face]])
        color = self.colors.get((component, face), (240, 240, 240))
        return Image.new('RGB', (16, 16), color), panel.min(axis=0), panel.max(axis=0), panel


class JointCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        painted_net.save_snapshot(painted_net.BUNDLED_TEMPLATE, cls.folder/'baseline')
        cls.parts, cls.texture = painted_net.load_snapshot(cls.folder/'baseline')

    def audit(self, texture):
        report = joint_check.check_joints(texture, self.folder, painted_net.LABELS)
        saved = json.loads((self.folder/'joint-check.json').read_text(encoding='utf-8'))
        self.assertEqual(report, saved)
        with Image.open(self.folder/'joint-check.png') as image:
            image.verify()
        return {tuple(row['parts']): row for row in report['joints']}

    def test_uniform_fur_covers_all_eight_joints_including_narrow_overlaps(self):
        rows = self.audit(SolidTexture(self.parts))
        self.assertEqual(set(rows), {(1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9)})
        self.assertEqual(sum(len(r['segments']) for r in rows.values()), 37)
        for row in rows.values():
            self.assertFalse(row['review'])
            self.assertEqual(row['status'], 'checked')
            for segment in row['segments']:
                self.assertGreater(segment['samples'], 80)
                self.assertEqual(segment['p95_rgb'], 0)
        # On the outer flank the paw overhangs the torso. The exposed strip
        # switches to the torso side and the back of the paw.
        self.assertIn([0, 4], [s['faces'] for s in rows[2, 5]['segments']])
        self.assertIn([2, 2], [s['faces'] for s in rows[2, 5]['segments']])

    def test_only_exposed_ear_marking_triggers_review(self):
        # Face 2 is entirely hidden under the left ear. Face 0 is its outer wall.
        dark = (20, 20, 20)
        rows = self.audit(SolidTexture(self.parts, {(2, 2): dark}))
        self.assertFalse(any(row['review'] for row in rows.values()))
        rows = self.audit(SolidTexture(self.parts, {(2, 0): dark}))
        self.assertEqual([pair for pair, row in rows.items() if row['review']], [(1, 3)])
        flagged = [s for s in rows[1, 3]['segments'] if s['review']]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]['faces'], [5, 0])
        self.assertEqual(flagged[0]['p95_rgb'], 220)

    def test_sloped_contact_samples_match_world_coordinates(self):
        x, y, _ = np.eye(3)
        _, support, patches = base.joint_geometry(self.parts, 1, [3], x, y)
        patch, child = patches[3]
        loop = joint_check.contact_loop(self.parts[0], support, patch, x, y)
        centre = loop[:-1].mean(axis=0)
        self.assertGreater(np.ptp(loop[:, 2]), 1)
        for a, b in zip(loop, loop[1:]):
            for component, contact in [(0, support), (2, child)]:
                face, strip, valid = joint_check.sample_strip(self.texture, component, contact, a, b, centre)
                part = self.parts[component]
                normal = painted_net.normal(part, face)
                panel = part.vertices[part.faces[face]]
                direction = np.cross(normal, b-a)
                direction /= np.linalg.norm(direction)
                target = a-centre if face == contact else panel.mean(axis=0)-a
                if direction @ target < 0:
                    direction *= -1
                points = np.linspace(a, b, joint_check.SAMPLES) + joint_check.OFFSETS[2]*direction
                self.assertTrue(valid[2].any())
                expected = self.texture.colors(component, face, points[valid[2]])
                np.testing.assert_allclose(strip[2, valid[2]], expected, atol=1)

    def test_missing_contact_does_not_skip_the_other_ear(self):
        parts = self.parts.copy()
        ear = parts[2]
        parts[2] = base.Part(ear.name, ear.vertices+[0, 0, 2], ear.faces)
        rows = self.audit(SolidTexture(parts))
        self.assertEqual(rows[1, 3]['status'], 'no_contact')
        self.assertTrue(rows[1, 3]['review'])
        self.assertEqual(rows[1, 3]['segments'], [])
        self.assertEqual(rows[1, 4]['status'], 'checked')
        self.assertFalse(rows[1, 4]['review'])


if __name__ == '__main__':
    unittest.main()
