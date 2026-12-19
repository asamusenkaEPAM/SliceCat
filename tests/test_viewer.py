"""Exercise the offline assembly viewer, including its depth and picking buffers."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'skills/slicecat'
sys.path.insert(0, str(ROOT/'scripts'))
import color_reference
import painted_net
import reference_cat as base


class ViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        painted_net.save_snapshot(painted_net.BUNDLED_TEMPLATE, cls.folder/'snapshot')
        cls.parts, cls.texture = painted_net.load_snapshot(cls.folder/'snapshot')
        cls.obj = painted_net.BUNDLED_TEMPLATE/'cat.obj'
        cls.html = (painted_net.BUNDLED_TEMPLATE/'cat.html').read_text(encoding='utf-8')
        cls.records = json.loads(re.search(r'const assemblyData = (.*);\n', cls.html)[1])
        cls.nets = json.loads(re.search(r'const netData = (.*);\n', cls.html)[1])

    def test_snapshot_matches_standalone_export_and_pdf(self):
        target = self.folder/'cat.html'
        layout = base.packing(self.parts)
        data = json.loads(re.search(r'const textureData = (.*);\n', self.html)[1])
        color_reference.write_viewer(target, ROOT/'assets/viewer.html', self.obj, self.parts, layout, data)
        exported = target.read_text(encoding='utf-8')
        # Geometry libraries can choose different starting vertices for the same loop.
        def without_contacts(html):
            return re.sub(r'const assemblyData = .*;\n', '', html, count=1)

        self.assertTrue(without_contacts(self.html) == without_contacts(exported),
                        'Regenerate the bundled HTML with the current viewer scripts')
        self.assertFalse('<script src=' in exported)
        generated = json.loads(re.search(r'const assemblyData = (.*);\n', exported)[1])
        self.assertEqual(len(generated), len(self.records))
        for record, current in zip(self.records, generated):
            for key in ('name', 'page', 'support'):
                self.assertEqual(record.get(key), current.get(key))
            for a, b in ((record, current), (current, record)):
                for vertex in a.get('contact', []):
                    self.assertTrue(any(np.allclose(vertex, v) for v in b['contact']))
        self.assertEqual(len(data), sum(len(p.faces) for p in self.parts))
        mapping = json.loads(self.obj.with_suffix('.json').read_text(encoding='utf-8'))
        for face in mapping['faces']:
            self.assertEqual(self.records[face['part']-1]['page'], face['page'])
        self.assertEqual(sum('contact' in r for r in self.records), 8)
        for i, record in enumerate(self.records):
            if i == 1:
                self.assertNotIn('support', record)
                continue
            contact = np.array(record['contact'])
            for part in (self.parts[i], self.parts[record['support']-1]):
                planes = [(contact-part.vertices[ids[0]]) @ painted_net.normal(part, face)
                          for face, ids in enumerate(part.faces)]
                self.assertTrue(np.max(planes) < 1e-5)
                self.assertTrue(any(np.max(np.abs(distances)) < 1e-5 for distances in planes))

    def test_interactive_paper_matches_pdf_and_texture_placement(self):
        mapping = json.loads(self.obj.with_suffix('.json').read_text(encoding='utf-8'))
        self.assertEqual(len(self.nets), len(self.parts))
        self.assertEqual(len(mapping['faces']), sum(len(net['faces']) for net in self.nets))
        for face in mapping['faces']:
            group, index = face['part']-1, face['face']
            net = self.nets[group]
            paper = np.array(net['faces'][index])
            expected = np.array(face['paper_mm'])*[1, -1]+[0, 297]
            np.testing.assert_allclose(paper, expected, atol=1e-5, rtol=0)
            xy = np.array(self.texture.records[group, index]['xy'])
            image = -xy[:, ::-1] if net['rotated'] else xy*[1, -1]
            np.testing.assert_allclose(image+net['origin'], paper, atol=2e-5, rtol=0)

    def test_seams_join_the_same_vertices_and_match_pdf_numbers(self):
        for i, part in enumerate(self.parts):
            net = self.nets[i]
            labels = [label['text'] for label in net['labels']]
            self.assertEqual(len(net['folds']), len(part.hinges))
            self.assertEqual(len(net['seams']), len(part.seams))
            for (edge, number), seam in zip(part.seams.items(), net['seams']):
                self.assertEqual(seam['number'], f'{i+1}.{number}')
                self.assertEqual(labels.count(seam['number']), 2)
                self.assertEqual(seam['faces'][0], part.tabs[edge][0])
                for f, name in zip(seam['faces'], ('base', 'edge')):
                    points = [net['faces'][f][list(part.faces[f]).index(v)] for v in edge]
                    self.assertEqual(points, seam[name])

    def test_legacy_model_keeps_pages_without_inventing_contact(self):
        parts = base.make_model()
        for p in parts:
            base.unfold(p)
        records = color_reference.viewer_assembly(parts, base.packing(parts))
        self.assertNotIn('contact', records[8])
        self.assertEqual(records[8]['support'], 2)
        self.assertEqual(records[4]['page'], 3)
        self.assertEqual(self.records[4]['page'], 2)

    def test_animation_highlights_and_picking(self):
        core = (ROOT/'scripts/viewer.js').read_text(encoding='utf-8').split('const $ =')[0]
        rasterizer = (ROOT/'scripts/texture_view.js').read_text(encoding='utf-8')
        nets = (ROOT/'scripts/nets.js').read_text(encoding='utf-8')
        checks = Path(__file__).with_name('viewer_checks.js').read_text(encoding='utf-8')
        script = core + rasterizer + nets + checks
        payload = dict(obj=self.obj.read_text(), records=self.records, nets=self.nets)
        subprocess.run(['node', '-e', script], check=True, input=json.dumps(payload).encode())


if __name__ == '__main__':
    unittest.main()
