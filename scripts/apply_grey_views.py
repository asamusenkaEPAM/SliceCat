"""Project the approved five-view character sheet onto the compact cat."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_fill_holes

from grey_prototype import ROOT, make_prototype, studio_render
from color_reference import ReferenceTexture, viewer
import reference_cat as base
from photo_texture import image_samples


CAMERAS = np.array([[0,-1,0],[-1,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
FRAMES = [(100,20,410,467), (565,20,913,468), (1090,20,1425,468),
          (100,525,410,963), (600,590,925,946)]


def axes_for(camera):
    right = np.cross([0,0,1], camera)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.,0,0])
    right /= np.linalg.norm(right)
    return np.array([right, -np.cross(camera,right)])


class MultiViewTexture(ReferenceTexture):
    def __init__(self, parts, sheet):
        self.parts = parts
        with Image.open(sheet) as image:
            self.sheet = np.asarray(image.convert("RGB"))
        if self.sheet.shape[:2] != (1024,1536):
            raise ValueError("This registration expects the approved 1536x1024 sheet.")
        self.axes = [axes_for(camera) for camera in CAMERAS]
        self.frames = []
        for x0,y0,x1,y1 in FRAMES:
            crop = self.sheet[y0:y1,x0:x1]
            foreground = binary_fill_holes(crop.min(axis=2) < 205)
            distance = distance_transform_edt(np.pad(foreground,1))[1:-1,1:-1]
            self.frames.append(np.clip((distance-3)/14,0,1))
        with Image.open(ROOT/"assets/grey_coat_art.png") as image:
            self.coat = np.asarray(image.convert("RGB"))
        # Use the approved sheet's coat tone as the common seam colour baseline.
        reference = self.sheet[700:750,225:280].reshape(-1,3).mean(axis=0)
        self.gain = reference/np.maximum(self.coat.reshape(-1,3).mean(axis=0),1)

    def source_pixels(self, view, component, xyz):
        x,y,z = xyz.T
        if component == 8:
            part = self.parts[8]
            start = part.vertices[:5].mean(axis=0)
            end = part.vertices[5:].mean(axis=0)
            source = {
                0: ((283,400),(374,155)),
                1: ((638,407),(607,144)),
                2: ((1374,409),(1390,145)),
                3: ((218,917),(155,685)),
                4: ((812,688),(905,627)),
            }[view]
            q = xyz@self.axes[view].T
            a,b = np.array([start,end])@self.axes[view].T
            u = b-a
            length = np.linalg.norm(u)
            u /= length
            v = np.array([-u[1],u[0]])
            p,r = np.asarray(source,dtype=float)
            direction = (r-p)/length
            perpendicular = np.array([-direction[1],direction[0]])
            return p+np.outer((q-a)@u,direction)+np.outer((q-a)@v,perpendicular)
        if view == 0:
            u = 256+x*3.8
            v = np.interp(z,[0,29,47,77,102,123],[465,365,287,170,85,27])
            if component in (4,5):
                center = -16 if component == 4 else 16
                u = (203 if component == 4 else 307)+(x-center)*3.3
                v = 465-z*(110/29.1)
            return np.column_stack((u,v))
        if view in (1,2):
            sign = -1 if view == 1 else 1
            q = sign*y
            head = component in (0,2,3)
            center = (755 if head else 806) if view == 1 else (1247 if head else 1195)
            u = center+q*(5.7 if head else 4.3)
            if component == 0:
                # The eyes belong to the front. Profile eyes must not repeat
                # on the flat cheek panels of the paper model.
                u = (772 if view == 1 else 1230)+q*2.4
            v = np.interp(z,[0,29,47,78,102,123],[465,360,281,184,103,29])
            return np.column_stack((u,v))
        if view == 3:
            # The reference tail overlaps the left of the rear view. Reflect
            # the unobstructed coat half rather than printing a second tail.
            return np.column_stack((256+abs(x)*3.8,
                np.interp(z,[0,29,47,77,103,123],[963,867,783,680,591,535])))
        head = component in (0,2,3)
        return np.column_stack((762+x*(1.25 if head else 3.8),
                                (766-y*5.8) if head else (815-y*6)))

    def colors(self, component, face, xyz):
        part = self.parts[component]
        center = part.vertices.mean(axis=0)
        half = np.maximum(np.ptp(part.vertices,axis=0)/2,1)
        local = (xyz-center)/half
        smooth_normal = np.sign(local)*abs(local)**5
        smooth_normal /= np.maximum(np.linalg.norm(smooth_normal,axis=1,keepdims=True),1e-8)
        tile = np.column_stack((xyz[:,0]+.31*xyz[:,1],-xyz[:,2]))/44
        fallback = image_samples(self.coat,(tile%1)*(np.array(self.coat.shape[1::-1])-1))*self.gain
        total = np.zeros_like(fallback,dtype=float)
        weights = np.zeros(len(xyz))
        for view,camera in enumerate(CAMERAS):
            # Component-local projections remain continuous at occlusion edges.
            # Scene depth is useful for rendering, but switching to a fallback
            # at a neighbouring component's silhouette creates striped seams.
            confidence = np.clip(smooth_normal@camera,0,1)**3
            uv = self.source_pixels(view,component,xyz)
            x0,y0,x1,y1 = FRAMES[view]
            uv[:,0] = np.clip(uv[:,0],x0,x1-1)
            uv[:,1] = np.clip(uv[:,1],y0,y1-1)
            ij = np.rint(uv-[x0,y0]).astype(int)
            ij[:,0] = np.clip(ij[:,0],0,x1-x0-1)
            ij[:,1] = np.clip(ij[:,1],0,y1-y0-1)
            mask = self.frames[view][ij[:,1],ij[:,0]]
            samples = image_samples(self.sheet,uv)*mask[:,None]+fallback*(1-mask[:,None])
            total += samples*confidence[:,None]
            weights += confidence
        covered = weights > 1e-6
        fallback[covered] = total[covered]/weights[covered,None]
        return np.clip(fallback,0,255).astype("uint8")

    @lru_cache(maxsize=96)
    def face_map(self, component, face):
        part = self.parts[component]
        coords = np.array([part.flat[face][i] for i in part.faces[face]])
        image,lo,hi = self.bitmap(component,face,coords,density=10)
        return image,lo,hi,coords


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output/grey-multiview")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    parts,_ = make_prototype()
    for part in parts:
        base.unfold(part)
    texture = MultiViewTexture(parts,ROOT/"output/grey-views/character-sheet.png")
    studio_render(args.output/"cat.png",parts,texture)
    texture.preview(args.output/"views.png")
    placements = base.packing(parts)
    base.export_obj(args.output/"cat.obj",parts,placements)
    base.export_mapping(args.output/"cat.json",parts,placements)
    base.export_pdf(args.output/"cat.pdf",parts,placements,args.output/"cat.png",texture,assembly_verified=False)
    base.export_pdf(args.output/"cat_base.pdf",parts,placements,args.output/"cat.png",assembly_verified=False)
    viewer(args.output/"cat.html",texture,ROOT/"skills/pure-python-papercraft/assets/viewer.html",
           args.output/"cat.obj")


if __name__ == "__main__":
    main()
