"""Nine-piece white cat with bevelled paws and tapered octagonal shoulders."""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from grey_prototype import ROOT,make_prototype,studio_render
import reference_cat as base

OUT = ROOT/'output/soft-shape-trial'


def ring(profile, scale, center, z):
    xy = profile*scale+center
    return np.column_stack((xy,np.full(len(xy),z)))


def make_soft_shape():
    parts,_ = make_prototype()
    # Three homothetic octagons keep the broad side panels planar.
    profile = base.octagon(53,40,9)
    parts[1] = base.solid('Туловище',np.vstack([
        ring(profile,.94,[0,5],0),
        ring(profile,1,[0,5],22),
        ring(profile,.68,[0,5],47),
    ]))
    for i,sign in ((4,-1),(5,1)):
        profile = base.octagon(22,20,5)
        rings=[]
        for z,scale in ((0,1),(22,.72)):
            # Broad rear facet follows the front facet of the torso below
            # the shoulder break, leaving a practical glue contact area.
            body_scale = .94+.06*z/22 if z<=22 else 1-.32*(z-22)/25
            rear = 5-20*body_scale
            rings.append(ring(profile,scale,[sign*15,rear-10*scale],z))
        parts[i] = base.solid(parts[i].name,np.vstack(rings))
    # A planar inner wall touches the lower torso side. Above the shoulder
    # break the torso recedes, leaving clearance instead of an intersection.
    for i,sign in ((6,-1),(7,1)):
        yz = base.octagon(29,29,5)+[9,14.5]
        inner = np.column_stack((sign*26.5*(.94+.06*yz[:,1]/22),yz))
        outer = np.column_stack((sign*(35-.16*yz[:,1]),yz))
        parts[i] = base.solid(parts[i].name,np.vstack((inner,outer)))
    return parts


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts = make_soft_shape()
    for part in parts:
        base.unfold(part)
    placements = base.packing(parts)
    studio_render(OUT/'cat.png',parts,contact_shadows=False)
    old,_ = make_prototype()
    studio_render(OUT/'before.png',old,contact_shadows=False)
    base.preview(OUT/'views.png',parts)
    base.export_obj(OUT/'cat.obj',parts,placements)
    base.export_mapping(OUT/'cat.json',parts,placements)
    source = ROOT/'skills/pure-python-papercraft/assets/viewer.html'
    html = re.sub(r'const obj = .*?;\r?\n',lambda _: 'const obj = '+json.dumps((OUT/'cat.obj').read_text())+';\n',source.read_text(encoding='utf-8'),count=1)
    html = html.replace('Базовая модель кота','Белый кот · мягкая форма')
    (OUT/'cat.html').write_text(html,encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',25)
    images=[Image.open(OUT/f).convert('RGB') for f in ('before.png','cat.png')]
    canvas=Image.new('RGB',(1000,800),(247,247,245))
    for i,(image,label) in enumerate(zip(images,['До','После'])):
        image.thumbnail((500,740))
        canvas.paste(image,(i*500+(500-image.width)//2,50))
        ImageDraw.Draw(canvas).text((i*500+25,15),label,font=font,fill='#333333')
    canvas.save(OUT/'comparison.png')
    print('Faces:',[len(p.faces) for p in parts], 'net pages:',max(p[0] for p in placements)+1)


if __name__ == '__main__':
    main()
