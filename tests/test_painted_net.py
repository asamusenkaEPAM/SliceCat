"""Check that atlas painting changes material while preserving its model."""

from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

RUNTIME=Path(__file__).resolve().parents[1]/'skills/slicecat'
sys.path.insert(0,str(RUNTIME/'scripts'))
import reference_cat as base
from color_reference import viewer
import painted_net


class FixtureTexture:
    def __init__(self,parts):
        self.parts=parts

    def face_map(self,component,face):
        p=self.parts[component]
        xy=np.array([p.flat[face][v] for v in p.faces[face]])
        y,x=np.mgrid[:32,:32]
        rgb=np.stack((30+x*4,35+y*4,np.full_like(x,40+component*12)),axis=-1).astype('uint8')
        return Image.fromarray(rgb),xy.min(axis=0),xy.max(axis=0),xy


class PaintedNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.original=base.make_model()
        for part in cls.original: base.unfold(part)
        source=cls.root/'source'; source.mkdir()
        base.export_obj(source/'cat.obj',cls.original,base.packing(cls.original))
        viewer(source/'cat.html',FixtureTexture(cls.original),RUNTIME/'assets/viewer.html',source/'cat.obj')
        cls.work=cls.root/'work'
        painted_net.prepare(source,cls.work)
        for name in ('head','body','extras'):
            shutil.copyfile(cls.work/(name+'-before.png'),cls.work/(name+'-painted.png'))
        cls.parts,cls.snapshot=painted_net.load_snapshot(cls.work/'baseline')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_painting_preserves_nine_component_geometry(self):
        texture=painted_net.PaintedTexture(self.parts,self.snapshot,self.work)
        self.assertEqual(set(texture.sheets),set(range(9)))
        for original,loaded in zip(self.original,self.parts):
            np.testing.assert_allclose(original.vertices,loaded.vertices,atol=1e-8,rtol=0)
            self.assertEqual(original.faces,loaded.faces)

    def test_upright_atlas_round_trip_keeps_surface_registration(self):
        texture=painted_net.PaintedTexture(self.parts,self.snapshot,self.work)
        errors=[]
        for c,part in enumerate(self.parts):
            for f,ids in enumerate(part.faces):
                paper=np.array([part.flat[f][v] for v in ids])
                points=paper.mean(axis=0)[None,:]
                xyz=part.vertices[ids].mean(axis=0)[None,:]
                errors.extend(abs(texture.sample_paper(c,points).astype(float)-self.snapshot.colors(c,f,xyz).astype(float)).ravel())
        self.assertLess(np.mean(errors),2.0)
        self.assertLess(np.max(errors),12.0)

    def test_approved_face_is_locked_until_explicitly_repainted(self):
        locked=painted_net.PaintedTexture(self.parts,self.snapshot,self.work)
        unlocked=painted_net.PaintedTexture(self.parts,self.snapshot,self.work,keep_face=False)
        for texture in (locked,unlocked):
            texture.sheets[0]=np.full((1024,1536,3),[8,16,24],dtype='uint8')
        f=locked.locked_face
        np.testing.assert_array_equal(np.asarray(locked.face_map(0,f)[0]),np.asarray(self.snapshot.face_map(0,f)[0]))
        image=np.asarray(unlocked.face_map(0,f)[0])
        np.testing.assert_allclose(image.mean(axis=(0,1)),[8,16,24],atol=1)

    def test_protected_chest_survives_side_repainting(self):
        texture=painted_net.PaintedTexture(self.parts,self.snapshot,self.work)
        chest=painted_net.primary_face(self.parts[1],1)
        texture.protected_faces.add((1,chest))
        texture.sheets[1]=np.full((1024,1536,3),[8,16,24],dtype='uint8')
        np.testing.assert_array_equal(np.asarray(texture.face_map(1,chest)[0]),np.asarray(self.snapshot.face_map(1,chest)[0]))
        side=next(f for f in range(len(self.parts[1].faces)) if abs(painted_net.normal(self.parts[1],f)[0])>.8)
        part=self.parts[1]
        point=np.array([part.flat[side][v] for v in part.faces[side]]).mean(axis=0)[None,:]
        np.testing.assert_allclose(texture.paper_colors(1,side,point),[[8,16,24]],atol=1)

    def test_new_pet_policy_replaces_face_without_extra_render_flags(self):
        policy=self.work/'painting-policy.json'
        previous=policy.read_bytes()
        try:
            policy.write_text(json.dumps(dict(preserve_face=False)),encoding='utf-8')
            _,texture=painted_net.load_painted_work(self.work)
            self.assertFalse(texture.keep_face)
            texture.sheets[0]=np.full((1024,1536,3),[8,16,24],dtype='uint8')
            image=np.asarray(texture.face_map(0,texture.locked_face)[0])
            np.testing.assert_allclose(image.mean(axis=(0,1)),[8,16,24],atol=1)
        finally:
            policy.write_bytes(previous)

    def test_existing_result_policy_keeps_the_approved_face(self):
        _,texture=painted_net.load_painted_work(self.work)
        self.assertTrue(texture.keep_face)
        self.assertEqual(json.loads((self.work/'painting-policy.json').read_text())['preserve_face'],True)

    def test_guide_follows_face_policy(self):
        for name, source, flag, keep in [('bundled', None, None, False),
                                         ('edit', self.root/'source', None, True),
                                         ('new', self.root/'source', True, False)]:
            work = self.root / name
            with patch.object(painted_net, 'prepare_page') as prepare_page:
                painted_net.prepare(source, work, flag)
            policy = json.loads((work / 'painting-policy.json').read_text())
            self.assertEqual(policy['preserve_face'], keep)
            self.assertEqual(prepare_page.call_args_list[0].kwargs['keep_face'], keep)
            self.assertEqual(painted_net.face_label(0, 1, self.parts[0], 1, keep),
                             'FACE - KEEP' if keep else 'FACE - REPAINT')


if __name__=='__main__': unittest.main()
