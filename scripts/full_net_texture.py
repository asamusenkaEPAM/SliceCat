"""Paint all nine fixed cat components in paper space, preserving the face."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from shapely import contains_xy
from shapely.geometry import Polygon

from net_texture_trial import ROOT,model,NetTexture,SIZE
from apply_grey_views import MultiViewTexture
from color_reference import viewer
from grey_prototype import studio_render
from photo_texture import grid,barycentric,image_samples
import reference_cat as base

OUT=ROOT/'output/full-net-cat'
BODY=ROOT/'output/net-texture-upright'


def normal(part,face):
    w=part.vertices[part.faces[face]]
    n=np.cross(w[1]-w[0],w[2]-w[0])
    return n/np.linalg.norm(n)


def primary_face(part,component):
    camera=np.array([-1 if component==6 else 1,0,0]) if component in (6,7) else np.array([0,-1,0])
    return max(range(len(part.faces)),key=lambda f: normal(part,f)@camera)


def face_label(component,face,part,primary):
    if component==0:
        if face==primary: return 'FACE - KEEP'
        n=normal(part,face)
        if n[2]>.6: return 'CROWN'
        if n[2]<-.6: return 'UNDERSIDE'
        if n[1]>.6: return 'BACK'
        return 'CHEEK'
    if component in (2,3): return 'INNER EAR' if face==primary else 'OUTER FUR'
    if component in (6,7): return 'THIGH' if face==primary else 'FUR'
    return 'TAIL FUR'


def prepare_page(parts,texture,name,components,cells,scale):
    atlas=np.full((SIZE[1],SIZE[0],3),255,dtype='uint8')
    guide=Image.new('RGB',SIZE,'white'); pen=ImageDraw.Draw(guide)
    metadata={}
    for component,cell in zip(components,cells):
        part=parts[component]; primary=primary_face(part,component)
        ids=part.faces[primary]; w=part.vertices[ids]
        paper=np.array([part.flat[primary][j] for j in ids])
        top=paper[w[:,2]>w[:,2].mean()].mean(axis=0)
        bottom=paper[w[:,2]<w[:,2].mean()].mean(axis=0)
        down=(bottom-top)/np.linalg.norm(bottom-top)
        right=np.array([-down[1],down[0]])
        matrix=np.vstack((right,down))*scale
        points=np.concatenate([list(v.values()) for v in part.flat.values()])@matrix.T
        lo,hi=points.min(axis=0),points.max(axis=0)
        x0,y0,x1,y1=cell
        assert hi[0]-lo[0]<x1-x0 and hi[1]-lo[1]<y1-y0,(component,hi-lo)
        offset=np.array([(x0+x1)/2,(y0+y1)/2])-(lo+hi)/2
        metadata[str(component)]=dict(matrix=matrix.tolist(),offset=offset.tolist(),primary=primary)
        for face,ids in enumerate(part.faces):
            paper=np.array([part.flat[face][j] for j in ids]); poly=paper@matrix.T+offset
            lower=np.maximum(0,np.floor(poly.min(axis=0)).astype(int))
            upper=np.minimum(SIZE,np.ceil(poly.max(axis=0)).astype(int)+1)
            pixels=grid(*lower,*(upper-lower))
            inside=contains_xy(Polygon(poly).buffer(.5),pixels[:,0]+.5,pixels[:,1]+.5)
            pixels=pixels[inside]
            coords=(pixels+.5-offset)@np.linalg.inv(matrix).T
            weights=barycentric(coords,paper[:3])
            world=weights@part.vertices[ids[:3]]
            atlas[pixels[:,1],pixels[:,0]]=texture.colors(component,face,world)
            pen.polygon([tuple(p) for p in poly],fill='#eee1c4' if face==primary else '#dddddd',outline='#808080',width=2)
            label=face_label(component,face,part,primary)
            pen.text(tuple(poly.mean(axis=0)),label,fill='black',font_size=13,anchor='mm')
        label={0:'HEAD',2:'LEFT EAR',3:'RIGHT EAR',6:'LEFT HAUNCH',7:'RIGHT HAUNCH',8:'TAIL'}[component]
        pen.text((x0,y0-28),label,fill='black',font_size=20)
    im=Image.fromarray(atlas); pen2=ImageDraw.Draw(im)
    for component,cell in zip(components,cells):
        label={0:'HEAD',2:'LEFT EAR',3:'RIGHT EAR',6:'LEFT HAUNCH',7:'RIGHT HAUNCH',8:'TAIL'}[component]
        pen2.text((cell[0],cell[1]-28),label,fill='#555555',font_size=20)
    im.save(OUT/(name+'-before.png')); guide.save(OUT/(name+'-guide.png'))
    (OUT/(name+'-registration.json')).write_text(json.dumps(metadata,indent=2),encoding='utf-8')


def prepare():
    parts=model(); texture=MultiViewTexture(parts,ROOT/'output/grey-views/character-sheet.png')
    prepare_page(parts,texture,'head',[0],[(20,65,1516,1000)],5.15)
    prepare_page(parts,texture,'extras',[2,3,6,7,8],
                 [(20,65,500,490),(520,65,1000,490),(20,550,500,1000),
                  (520,550,1000,1000),(1050,65,1516,1000)],4.75)


class FullNetTexture(NetTexture):
    def __init__(self,parts):
        self.parts=parts; self.registration={}; self.sheets={}
        for name,folder,file in [('body',BODY,'atlas-painted.png'),('head',OUT,'head-painted.png'),('extras',OUT,'extras-painted.png')]:
            reg_name='registration.json' if name=='body' else name+'-registration.json'
            reg=json.loads((folder/reg_name).read_text(encoding='utf-8'))
            image=np.asarray(Image.open(folder/file).convert('RGB').resize(SIZE,Image.Resampling.LANCZOS))
            for component,info in reg.items():
                self.registration[component]=info; self.sheets[int(component)]=image
        assert set(map(int,self.registration))==set(range(9))
        self.face_source=MultiViewTexture(parts,ROOT/'output/grey-views/character-sheet.png')
        self.locked_face=primary_face(parts[0],0)

    def sample_paper(self,component,points):
        info=self.registration[str(component)]
        uv=points@np.asarray(info['matrix']).T+info['offset']
        return image_samples(self.sheets[component],uv)

    @lru_cache(maxsize=96)
    def face_map(self,component,face):
        # Identity is anchored to the already approved face bitmap.
        if component==0 and face==self.locked_face:
            return self.face_source.face_map(component,face)
        return super().face_map(component,face)


def build():
    parts=model(); texture=FullNetTexture(parts)
    studio_render(OUT/'cat.png',parts,texture)
    texture.preview(OUT/'views.png')
    placements=base.packing(parts)
    base.export_obj(OUT/'cat.obj',parts,placements)
    base.export_mapping(OUT/'cat.json',parts,placements)
    viewer(OUT/'cat.html',texture,ROOT/'skills/pure-python-papercraft/assets/viewer.html',OUT/'cat.obj')
    html=OUT/'cat.html'
    html.write_text(html.read_text(encoding='utf-8').replace('Базовая модель кота','Кот · рисунок по развёртке'),encoding='utf-8')
    base.export_pdf(OUT/'cat.pdf',parts,placements,OUT/'cat.png',texture,assembly_verified=False)
    base.export_pdf(OUT/'cat_base.pdf',parts,placements,OUT/'cat.png',assembly_verified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','build'])
    args=parser.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    prepare() if args.mode=='prepare' else build()
