"""Paint a shared paper-space atlas for the torso and two front paws."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from apply_grey_views import MultiViewTexture
from grey_prototype import ROOT, make_prototype, studio_render
from color_reference import viewer
from photo_texture import image_samples, grid
import reference_cat as base

OUT = ROOT / 'output/net-texture-trial'
SIZE = (1536, 1024)
PARTS = (1, 4, 5)


def model():
    parts, _ = make_prototype()
    for part in parts:
        base.unfold(part)
    return parts


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = model()
    texture = MultiViewTexture(parts, ROOT/'output/grey-views/character-sheet.png')
    atlas = Image.new('RGB', SIZE, 'white')
    pen = ImageDraw.Draw(atlas)
    metadata = {}
    # Separate connected nets; all have the same pixels/mm.
    scale = 5.5
    for component, cell in zip(PARTS, [(35, 90, 925, 930), (960, 70, 1510, 485), (960, 565, 1510, 980)]):
        part = parts[component]
        coords = np.concatenate([list(f.values()) for f in part.flat.values()])
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        span = (hi-lo)*scale
        x0,y0,x1,y1 = cell
        assert span[0] < x1-x0 and span[1] < y1-y0, (component,span)
        origin = np.array([(x0+x1-span[0])/2, (y0+y1-span[1])/2])
        metadata[str(component)] = dict(lo=lo.tolist(), hi=hi.tolist(), origin=origin.tolist(), scale=scale)
        for face in range(len(part.faces)):
            image, lower, upper, paper = texture.face_map(component, face)
            a = origin + (np.array([lower[0],hi[1]-upper[1]])-np.array([lo[0],0]))*scale
            size = np.maximum(1,np.rint((upper-lower)*scale).astype(int))
            image = image.resize(tuple(size),Image.Resampling.LANCZOS)
            polygon = origin+(paper-np.array([lo[0],hi[1]]))*[scale,-scale]
            mask = Image.new('L',SIZE)
            ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon],fill=255)
            layer = Image.new('RGB',SIZE,'white'); layer.paste(image,tuple(np.rint(a).astype(int)))
            atlas.paste(layer,mask=mask)
        label = 'TORSO' if component == 1 else ('LEFT FRONT PAW' if component == 4 else 'RIGHT FRONT PAW')
        pen = ImageDraw.Draw(atlas)
        pen.text((x0,y0-30),label,fill=(80,80,80),font_size=22)
    atlas.save(OUT/'atlas-before.png')
    (OUT/'registration.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


class NetTexture(MultiViewTexture):
    def __init__(self, parts, atlas):
        super().__init__(parts,ROOT/'output/grey-views/character-sheet.png')
        self.atlas = np.asarray(Image.open(atlas).convert('RGB').resize(SIZE,Image.Resampling.LANCZOS))
        self.registration = json.loads((OUT/'registration.json').read_text(encoding='utf-8'))

    def sample_paper(self, component, points):
        info = self.registration[str(component)]
        if 'matrix' in info:
            uv = points@np.asarray(info['matrix']).T+info['offset']
        else:
            uv = np.asarray(info['origin'])+(points-[info['lo'][0],info['hi'][1]])*[info['scale'],-info['scale']]
        return image_samples(self.atlas,uv)

    def safe_sample(self, component, face, points):
        """Keep filtering inside the exact polygon despite generator edge drift."""
        part = self.parts[component]
        polygon = np.array([part.flat[face][v] for v in part.faces[face]])
        center = polygon.mean(axis=0)
        points = points.copy()
        for _ in range(2):
            for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
                tangent = (b-a)/np.linalg.norm(b-a)
                inward = np.array([-tangent[1],tangent[0]])
                if (center-a)@inward < 0:
                    inward *= -1
                distance = (points-a)@inward
                points += np.maximum(.45-distance,0)[:,None]*inward
        return self.sample_paper(component,points).astype(float)

    def paper_colors(self, component, face, points):
        """Give paired cut edges the same colour within a narrow 1 mm band."""
        part = self.parts[component]
        color = self.safe_sample(component,face,points)
        total = np.zeros_like(color); weights = np.zeros(len(points))
        for edge in part.seams:
            a,b = edge
            if a not in part.flat[face] or b not in part.flat[face]:
                continue
            neighbours = [f for f,ids in enumerate(part.faces) if a in ids and b in ids]
            if face not in neighbours:
                continue
            p,q = np.array([part.flat[face][v] for v in edge])
            t = np.clip((points-p)@(q-p)/np.sum((q-p)**2),0,1)
            distance = np.linalg.norm(points-(p+t[:,None]*(q-p)),axis=1)
            weight = np.clip(1-distance/1.0,0,1)
            if not weight.any():
                continue
            target = np.zeros_like(color)
            for f in neighbours:
                u,v = np.array([part.flat[f][j] for j in edge])
                target += self.safe_sample(component,f,u+t[:,None]*(v-u)) / 2
            total += target*weight[:,None]; weights += weight
        active = weights > 0
        mix = np.minimum(weights[active],1)[:,None]
        color[active] = color[active]*(1-mix)+(total[active]/weights[active,None])*mix
        return color

    @lru_cache(maxsize=96)
    def face_map(self, component, face):
        if str(component) not in self.registration:
            return super().face_map(component,face)
        part = self.parts[component]
        paper = np.array([part.flat[face][i] for i in part.faces[face]])
        lo,hi = paper.min(axis=0),paper.max(axis=0)
        size = np.maximum(2,np.ceil((hi-lo)*10).astype(int))
        xy = (grid(0,0,*size)+.5)/size
        points = lo+xy*(hi-lo); points[:,1] = hi[1]-xy[:,1]*(hi[1]-lo[1])
        rgb = self.paper_colors(component,face,points)
        image = Image.fromarray(rgb.reshape(size[1],size[0],3).astype('uint8'))
        return image,lo,hi,paper


def build(atlas):
    parts = model()
    texture = NetTexture(parts,atlas)
    studio_render(OUT/'cat.png',parts,texture)
    texture.preview(OUT/'views.png')
    placements = base.packing(parts)
    base.export_obj(OUT/'cat.obj',parts,placements)
    viewer(OUT/'cat.html',texture,ROOT/'skills/pure-python-papercraft/assets/viewer.html',OUT/'cat.obj')
    html = OUT/'cat.html'
    html.write_text(html.read_text(encoding='utf-8').replace('Базовая модель кота','Текстура по развёртке · проба'),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','build'])
    parser.add_argument('--atlas',type=Path,default=OUT/'atlas-painted-v2.png')
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    OUT = args.output
    OUT.mkdir(parents=True,exist_ok=True)
    prepare() if args.mode == 'prepare' else build(args.atlas)
