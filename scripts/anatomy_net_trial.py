"""Paint large anatomical masses on the existing side and back surfaces."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from shapely.geometry import Point,Polygon

from grey_prototype import ROOT,studio_render
import painted_net as engine
from color_reference import viewer
import reference_cat as base

WORK=ROOT/'output/anatomy-net-cat-work'
OUT=ROOT/'output/anatomy-net-cat'


def prepare_guides():
    parts,_=engine.load_snapshot(WORK/'baseline')
    for name in ('head','body','extras'):
        registration=json.loads((WORK/(name+'-registration.json')).read_text(encoding='utf-8'))
        image=Image.new('RGB',engine.SIZE,'white'); pen=ImageDraw.Draw(image)
        for key,info in registration.items():
            c=int(key); part=parts[c]; matrix=np.asarray(info['matrix']); offset=np.asarray(info['offset'])
            def uv(xy): return np.asarray(xy)@matrix.T+offset
            for f,ids in enumerate(part.faces):
                world=part.vertices[ids]; paper=np.array([part.flat[f][i] for i in ids]); poly=uv(paper)
                n=engine.normal(part,f); center=world.mean(axis=0)
                keep=c in (2,3,4,5,8) or (c in (0,1) and n[1]<-.8)
                if c==0:
                    label='FACE KEEP' if keep else ('HEAD BACK' if n[1]>.7 else ('CHEEK SIDE' if abs(n[0])>.95 else ('CROWN' if n[2]>.6 else ('UNDERSIDE' if n[2]<-.6 else 'BEVEL'))))
                elif c==1:
                    label='CHEST KEEP' if keep else ('BODY BACK' if n[1]>.7 else ('BODY SIDE' if abs(n[0])>.7 else 'HIDDEN'))
                elif c in (6,7): label='HAUNCH SIDE' if abs(n[0])>.8 else ('HAUNCH REAR' if n[1]>.7 else 'HAUNCH FUR')
                else: label='KEEP'
                pen.polygon([tuple(p) for p in poly],fill='#e5deca' if keep else '#dce7e7',outline='#777777',width=2)
                pen.text(tuple(poly.mean(axis=0)),label,fill='#222222',font_size=12,anchor='mm')
                def mark(xyz,text,color='#8d3030'):
                    param=(np.asarray(xyz)-world[0])@np.linalg.pinv(world[1:3]-world[0])
                    p=uv(paper[0]+param@(paper[1:3]-paper[0]))
                    if not Polygon(poly).buffer(-2).contains(Point(p)): return
                    pen.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=color)
                    pen.text(tuple(p+[4,0]),text,fill=color,font_size=12)
                if not keep and np.ptp(world[:,2])>10:
                    param=np.array([0,0,1.])@np.linalg.pinv(world[1:3]-world[0])
                    direction=param@(paper[1:3]-paper[0])@matrix.T
                    direction/=np.linalg.norm(direction)
                    p=poly.mean(axis=0); a=p+direction*20; b=p+direction*45; side=np.array([-direction[1],direction[0]])
                    pen.line([tuple(a),tuple(b)],fill='#34656c',width=3)
                    pen.polygon([tuple(b),tuple(b-direction*10+side*5),tuple(b-direction*10-side*5)],fill='#34656c')
                    pen.text(tuple(b),'UP',fill='#34656c',font_size=12)
                if c==0 and abs(n[0])>.95:
                    mark([center[0],-16,72],'CHEEK'); mark([center[0],5,88],'TEMPLE')
                elif c==0 and n[1]>.7:
                    mark([0,center[1],69],'NAPE'); mark([0,center[1],91],'SKULL')
                elif c==1 and abs(n[0])>.7:
                    mark([center[0],-5,37],'SHOULDER'); mark([center[0],6,24],'FLANK'); mark([center[0],17,14],'HAUNCH JOIN')
                elif c==1 and n[1]>.7:
                    mark([-12,center[1],36],'SHOULDER'); mark([12,center[1],36],'SHOULDER'); mark([0,center[1],24],'SPINE'); mark([8,center[1],17],'TAIL ROOT')
                elif c in (6,7) and abs(n[0])>.8:
                    mark([center[0],10,19],'HIP'); mark([center[0],1,5],'REAR FOOT')
        image.save(WORK/(name+'-anatomy-guide.png'))


class AnatomyTexture(engine.PaintedTexture):
    def __init__(self,parts,source):
        super().__init__(parts,source,WORK)
        for c,part in enumerate(parts):
            for f in range(len(part.faces)):
                if c in (2,3,4,5,8) or (c in (0,1) and engine.normal(part,f)[1]<-.8):
                    self.protected_faces.add((c,f))


def upright_back():
    parts,source=engine.load_snapshot(WORK/'baseline'); texture=AnatomyTexture(parts,source)
    baked=object.__new__(engine.SnapshotTexture)
    baked.parts=parts; baked.records={}; baked.images={}
    for f in range(len(parts[0].faces)):
        image,lo,hi,paper=texture.face_map(0,f)
        baked.images[0,f]=image
        baked.records[0,f]=dict(xy=paper.tolist(),lo=lo.tolist(),hi=hi.tolist())
    for name in ('head-before.png','head-painted.png','head-registration.json'):
        path=WORK/name; backup=path.with_name(path.stem+'-v1'+path.suffix)
        if not backup.exists(): shutil.copyfile(path,backup)
    rear=max(range(len(parts[0].faces)),key=lambda f:engine.normal(parts[0],f)[1])
    engine.prepare_page(parts,baked,'head',[0],[(20,65,1516,1000)],5.15,WORK,primary_faces={0:rear})
    prepare_guides()


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    parts,source=engine.load_snapshot(WORK/'baseline'); texture=AnatomyTexture(parts,source)
    studio_render(OUT/'cat.png',parts,texture)
    texture.preview(OUT/'views.png')
    placements=base.packing(parts)
    base.export_obj(OUT/'cat.obj',parts,placements); base.export_mapping(OUT/'cat.json',parts,placements)
    viewer(OUT/'cat.html',texture,ROOT/'skills/pure-python-papercraft/assets/viewer.html',OUT/'cat.obj')
    p=OUT/'cat.html'; p.write_text(p.read_text(encoding='utf-8').replace('Базовая модель кота','Кот · анатомия в текстуре'),encoding='utf-8')
    (OUT/'protected-faces.json').write_text(json.dumps(sorted(texture.protected_faces)),encoding='utf-8')


def export_print():
    parts,source=engine.load_snapshot(WORK/'baseline'); texture=AnatomyTexture(parts,source)
    placements=base.packing(parts)
    base.export_pdf(OUT/'cat.pdf',parts,placements,OUT/'cat.png',texture,assembly_verified=False)
    base.export_pdf(OUT/'cat_base.pdf',parts,placements,OUT/'cat.png',assembly_verified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('mode',choices=['guide','build','upright-back','pdf'])
    args=parser.parse_args()
    if args.mode=='guide': prepare_guides()
    elif args.mode=='upright-back': upright_back()
    elif args.mode=='pdf': export_print()
    else: build()
