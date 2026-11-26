"""Orient connected net islands so front anatomy is upright for painting."""

import json
import numpy as np
from PIL import Image,ImageDraw
from shapely import contains_xy
from shapely.geometry import Polygon

from net_texture_trial import ROOT,model,NetTexture,PARTS,SIZE
from photo_texture import grid

OUT=ROOT/'output/net-texture-upright'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts=model()
    old=NetTexture(parts,ROOT/'output/net-texture-trial/atlas-painted-v2.png')
    atlas=np.full((SIZE[1],SIZE[0],3),255,dtype='uint8')
    guide=Image.new('RGB',SIZE,'white'); pen=ImageDraw.Draw(guide)
    registration={}
    cells=[(15,80,1000,980),(1030,80,1520,475),(1030,550,1520,980)]
    for component,cell in zip(PARTS,cells):
        part=parts[component]
        for face,ids in enumerate(part.faces):
            w=part.vertices[ids]; n=np.cross(w[1]-w[0],w[2]-w[0]); n/=np.linalg.norm(n)
            if n[1]<-.8:
                front=face
                paper=np.array([part.flat[face][j] for j in ids])
                top=paper[w[:,2]>w[:,2].mean()].mean(axis=0)
                bottom=paper[w[:,2]<w[:,2].mean()].mean(axis=0)
                down=(bottom-top)/np.linalg.norm(bottom-top)
                # Keep world left/right orientation, not just vertical direction.
                x_vector=paper[np.argmax(w[:,0])]-paper[np.argmin(w[:,0])]
                right=np.array([-down[1],down[0]])
                if x_vector@right<0: right*=-1
                matrix=np.vstack((right,down))*5.3
                break
        points=np.concatenate([list(f.values()) for f in part.flat.values()])@matrix.T
        lo,hi=points.min(axis=0),points.max(axis=0)
        x0,y0,x1,y1=cell
        assert hi[0]-lo[0]<x1-x0 and hi[1]-lo[1]<y1-y0
        offset=np.array([(x0+x1)/2,(y0+y1)/2])-(lo+hi)/2
        registration[str(component)]=dict(matrix=matrix.tolist(),offset=offset.tolist())
        for face,ids in enumerate(part.faces):
            paper=np.array([part.flat[face][j] for j in ids])
            poly=paper@matrix.T+offset
            lower=np.maximum(0,np.floor(poly.min(axis=0)).astype(int))
            upper=np.minimum(SIZE,np.ceil(poly.max(axis=0)).astype(int)+1)
            pixels=grid(*lower,*(upper-lower))
            inside=contains_xy(Polygon(poly).buffer(0.4),pixels[:,0]+.5,pixels[:,1]+.5)
            pixels=pixels[inside]
            coords=(pixels+.5-offset)@np.linalg.inv(matrix).T
            rgb=old.paper_colors(component,face,coords)
            atlas[pixels[:,1],pixels[:,0]]=rgb.astype('uint8')
            pen.polygon([tuple(p) for p in poly],fill='#eee1c4' if face==front else '#dddddd',outline='#808080',width=2)
            if face==front:
                p=(top+bottom)/2@matrix.T+offset
                pen.text(tuple(p),'CHEST' if component==1 else 'PAW FRONT',fill='black',font_size=18,anchor='mm')
        label='TORSO' if component==1 else ('LEFT FRONT PAW' if component==4 else 'RIGHT FRONT PAW')
        ImageDraw.Draw(guide).text((x0,y0-30),label,fill='black',font_size=20)
    im=Image.fromarray(atlas); pen=ImageDraw.Draw(im)
    for label,cell in zip(['TORSO','LEFT FRONT PAW','RIGHT FRONT PAW'],cells):
        pen.text((cell[0],cell[1]-30),label,fill='#555555',font_size=20)
    im.save(OUT/'atlas-before.png'); guide.save(OUT/'painting-guide.png')
    (OUT/'registration.json').write_text(json.dumps(registration,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
