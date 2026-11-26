"""Two hand-foldable shells with photo-based kitten artwork. Units are mm."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon
from shapely.ops import unary_union

from box_cat import caption, pdf_path, register_font, textures


# Seen from the front, cheek and chin facets surround a single face panel.
CHEEKS = np.array([[-12,0],[12,0],[23,4],[29,12],[30,20],[26,28],[9,34],
                   [-9,34],[-26,28],[-30,20],[-29,12],[-23,4]], float)
BELLY = np.array([[-12,-10],[12,-10],[19,-4],[20,7],[15,16],[-15,16],
                  [-20,7],[-19,-4]], float)
NECK = 24
HEAD_HEIGHT = 1.15
TILT = np.radians(5)


def unit(v):
    return v / np.linalg.norm(v)


def across(v):
    return np.array([-v[1], v[0]])


@dataclass
class Panel:
    world: np.ndarray
    flat: np.ndarray
    art: str


class Shell:
    def __init__(self):
        self.panels = []
        self.tabs = []
        self.folds = []

    def attach(self, world, art, parent=None, edge=None):
        """The first two vertices are the hinge, in the same order in both spaces."""
        world = np.asarray(world, dtype=float)
        if parent is None:
            a, b = np.zeros(2), np.array([np.linalg.norm(world[1]-world[0]), 0.])
            sign = 1
        else:
            a, b = parent.flat[list(edge)]
            sign = -np.sign((parent.flat.mean(axis=0)-a) @ across(b-a))
            self.folds.append((a,b))
        du = unit(world[1]-world[0])
        side = world[2]-world[0]
        dv = unit(side - du*(du@side))
        delta = world-world[0]
        direction = unit(b-a)
        flat = a + np.outer(delta@du, direction) + np.outer(delta@dv, sign*across(direction))
        flat[:2] = [a,b]
        panel = Panel(world, flat, art)
        self.panels.append(panel)
        return panel

    def tab(self, panel, i, j, label, depth=6):
        a,b = panel.flat[[i,j]]
        u = unit(b-a)
        n = across(u)
        if (panel.flat.mean(axis=0)-a)@n > 0:
            n = -n
        inset = min(2, np.linalg.norm(b-a)*.15)
        self.tabs.append((np.array([a,b,b+depth*n-inset*u,a+depth*n+inset*u]),label))
        self.folds.append((a,b))

    def outline(self):
        polys = [Polygon(p.flat) for p in self.panels] + [Polygon(p) for p,_ in self.tabs]
        return unary_union([p.buffer(.00001, join_style=2) for p in polys]).buffer(-.00001, join_style=2)


def add_ring(shell, rim, inner, first, art):
    sides = {}
    for i in [(first+k)%len(rim) for k in range(len(rim))]:
        j = (i+1)%len(rim)
        prev = sides.get((i-1)%len(rim))
        sides[i] = shell.attach([inner[i],rim[i],rim[j],inner[j]], art, prev, (3,2))
    shell.tab(sides[(first-1)%len(rim)], 3, 2, "КЛЕЙ")
    return sides


def cap(shell, sides, vertices, i, front, art, tuck):
    order = [(i+k)%len(vertices) for k in range(len(vertices))]
    panel = shell.attach(vertices[order], art, sides[i], (0,3) if front else (1,2))
    j = order.index(tuck)
    shell.tab(panel, j, (j+1)%len(order), "ВНУТРЬ", 6)
    return panel, order


def ear_curve(a,b,tip,first_control,second_control):
    points = [a,b]
    for start,control,end in ((b,first_control,tip),(tip,second_control,a)):
        points.extend((1-t)**2*start+2*t*(1-t)*control+t*t*end for t in np.linspace(.1,1,10))
    return np.array(points[:-1])


def make_shells():
    head = Shell()
    front = np.c_[CHEEKS[:,0]*.89, np.full(len(CHEEKS),-8), NECK+CHEEKS[:,1]*.89*HEAD_HEIGHT]
    rear = np.c_[CHEEKS[:,0], np.full(len(CHEEKS),12), NECK+CHEEKS[:,1]*HEAD_HEIGHT]
    faces = add_ring(head, rear, front, 10, "head")
    face, order = cap(head, faces, front, 0, True, "head", 6)
    cap(head, faces, rear, 6, False, "back", 0)
    for side, i in (("right",5),("left",7)):
        a,b = front[[i,i+1]]
        # Curved outer contours, drawn as one scissor cut through each ear.
        sign = 1 if side=="right" else -1
        tip = np.array([sign*21.,-8, NECK+44+(side=="right")])
        inner = np.array([sign*18.,-8,tip[2]+1.7])
        outer = np.array([sign*26.,-8,tip[2]+4.5])
        controls = (inner,outer) if sign==1 else (outer,inner)
        world = ear_curve(a,b,tip,*controls)
        head.attach(world, "ear_"+side, face, (order.index(i),order.index(i+1)))
        head.folds.pop()  # Ears extend in the same plane as the face.

    body = Shell()
    bottom = np.c_[BELLY, np.zeros(len(BELLY))]
    top = np.c_[BELLY*.70+[0,1], np.full(len(BELLY),NECK)]
    # Trim every generator of the frustum at the same tilted neck plane.
    # This gives the assembled kitten a five-degree head tilt and planar sides.
    ratio = (NECK+np.tan(TILT)*bottom[:,0])/(NECK-np.tan(TILT)*(top[:,0]-bottom[:,0]))
    top = bottom+(top-bottom)*ratio[:,None]
    sides = add_ring(body, bottom, top, 0, "body")
    cap(body, sides, top, 0, True, "neck", 4)
    # The toes bend forwards to rest on the table. Attach each using a
    # subsegment of the front rim, so there is no separate piece to glue.
    front_panel = sides[0]
    def extension(world, material, edge, folded):
        a,b = front_panel.world[list(edge)]
        world = np.array(world)
        t = (world[:2]-a)@(b-a)/np.sum((b-a)**2)
        fa,fb = front_panel.flat[list(edge)]
        hinge = fa+t[:,None]*(fb-fa)
        parent = Panel(front_panel.world,np.vstack([hinge,front_panel.flat.mean(axis=0)]),"")
        body.attach(world,material,parent,(0,1))
        if not folded:
            body.folds.pop()

    for cx, side in ((-6.2,"left"),(6.2,"right")):
        toe = [(cx-5.6,-10,0),(cx+5.6,-10,0)]
        toe.extend((cx+5.6*np.cos(t),-10-6.5*np.sin(t),0) for t in np.linspace(.12,np.pi-.12,20))
        extension(toe,side+"_paw",(1,2),True)
    # Tail shares the free front edge at the sleeve seam. Its curl is a single
    # smooth external cut. Both endpoints of the root lie exactly on that edge.
    def tail_point(x,z):
        return np.array([x,-10+z/6,z])
    root = [bottom[0]+f*(top[0]-bottom[0]) for f in (.32,.035)]
    tail = list(root)
    here = root[-1]
    for control,end in [((-24,-1),(-27,8)),((-31,17),(-24,23)),((-19,27),(-17.5,23)),
                        ((-16.2,21),(-20.1,18)),((-25,14),(-21,10)),((-18,7),tuple(root[0][[0,2]]))]:
        control,end = tail_point(*control),tail_point(*end)
        tail.extend((1-t)**2*here+2*t*(1-t)*control+t*t*end for t in np.linspace(.1,1,10))
        here = end
    extension(tail[:-1],"tail",(1,0),False)
    return head, body


def kitten_art(photo, registration, head):
    art = textures(photo, registration)
    config = json.loads(registration.read_text(encoding="utf-8-sig"))
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    for side, rect in config.get("paw_patches", {}).items():
        art[side+"_paw"] = image.crop(tuple(rect))
    if "portrait_outline" in config:
        # Register the entire forehead, both ears and the chin continuously.
        anchors = list(CHEEKS * [.89,.89*HEAD_HEIGHT])
        pixels = list(config["portrait_outline"])
        for side, sign, edge in (("left",-1,7),("right",1,5)):
            ear = next(p for p in head.panels if p.art=="ear_"+side)
            targets = np.asarray(config["portrait_outline"])
            tip = np.array(config["landmarks"][side+"_ear"])
            controls = np.asarray(config["ear_controls"][side])
            boundary = ear_curve(targets[edge], targets[edge+1], tip, *controls)
            anchors.extend(ear.world[2:,[0,2]]-[0,NECK])
            pixels.extend(boundary[2:])
            eye = np.array(config["landmarks"][side+"_eye"])
            for dx,dz in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                anchors.append([sign*10.1+5.25*dx,15.7+4.8*dz])
                pixels.append(eye+[58*dx,-54*dz])
        anchors.append([0,9.1])
        pixels.append(config["landmarks"]["nose"])
        art["mapping"] = LinearNDInterpolator(anchors,pixels)
        art["portrait"] = np.asarray(image)
    return art


def sample(im, u, v):
    im = np.asarray(im)
    ix = np.clip(np.rint(u*(im.shape[1]-1)),0,im.shape[1]-1).astype(int)
    iy = np.clip(np.rint(v*(im.shape[0]-1)),0,im.shape[0]-1).astype(int)
    return im[iy,ix]


def panel_color(panel, xyz, art):
    x,y,z = xyz.T
    fur = sample(art["fur"], .5+.46*np.sin(x*.046+y*.061), .5+.46*np.sin(z*.055-y*.032))
    fur = (fur*.32 + np.array([43,35,40])*.68).astype("uint8")
    if panel.art=="neck":
        glue = (abs(x)<8)&(y>-4)&(y<9)
        fur[glue]=[227,221,216]
    if "mapping" in art and (panel.art=="head" or panel.art.startswith("ear_")):
        scale = 1 + (1/.89-1)*np.clip((y+8)/20,0,1)
        uv = art["mapping"](np.c_[x/scale,(z-NECK)/scale])
        # A rounded tip can extend beyond the landmark polygon. Continue
        # its inner fur locally instead of printing background on the ear.
        bad = ~np.isfinite(uv).all(axis=1)
        if bad.any():
            pos = np.c_[x[bad],z[bad]-NECK]
            uv[bad] = art["mapping"](pos*.84+[0,3])
        valid = np.isfinite(uv).all(axis=1)
        f = fur.copy()
        if valid.any():
            im = art["portrait"]
            color = sample(im,uv[valid,0]/(im.shape[1]-1),uv[valid,1]/(im.shape[0]-1))
            if panel.art.startswith("ear_"):
                # The cream studio background lies outside the ear contour.
                color = np.where((color.min(axis=1)>170)[:,None],fur[valid],color)
            f[valid] = color
        mix = np.clip(1-(y+8)/5,0,1)[:,None]**2
        return (mix*f+(1-mix)*fur).astype("uint8")
    if panel.art.startswith("ear_"):
        # Continue the actual ear photograph up the rounded outline.
        a,b = panel.world[:2]
        side = panel.art[4:]
        tip = panel.world[11]
        basis = np.array([(b-a)[[0,2]],(tip-a)[[0,2]]])
        uv = (xyz-a)[:,[0,2]] @ np.linalg.inv(basis)
        u = (1-uv[:,0]-.20*uv[:,1]) if side=="right" else 1-uv[:,0]-.8*uv[:,1]
        return sample(art[side+"_ear"],u,1-uv[:,1])
    if panel.art == "head":
        f = sample(art["face"], x/53.4+.5, 1-(z-NECK)/(30.26*HEAD_HEIGHT))
        mix = np.clip(1-(y+8)/6,0,1)[:,None]**2
        return (mix*f+(1-mix)*fur).astype("uint8")
    if panel.art == "body":
        front = sample(art["chest"],x/34+.5,1-z/NECK)
        mix = np.clip((4-y)/8,0,1)
        return (mix[:,None]*front+(1-mix[:,None])*fur).astype("uint8")
    if panel.art.endswith("_paw"):
        cx = -6.2 if panel.art.startswith("left") else 6.2
        return sample(art.get(panel.art,art["chest"]),.5+(x-cx)/14.5,.60-(y+10)/20)
    if panel.art=="tail":
        fur = sample(art["flank"],.1+.8*np.clip((x+29)/17,0,1),np.clip(1-z/26,.08,.92))
    return fur


def raster(panel, coords, art, density):
    lo,hi = coords.min(axis=0),coords.max(axis=0)
    w,h = np.maximum(2,np.ceil((hi-lo)*density).astype(int))
    gx,gy = np.meshgrid(lo[0]+(np.arange(w)+.5)*(hi[0]-lo[0])/w,
                        hi[1]-(np.arange(h)+.5)*(hi[1]-lo[1])/h)
    basis = coords[1:3]-coords[0]
    uv = (np.c_[gx.ravel(),gy.ravel()]-coords[0]) @ np.linalg.inv(basis)
    xyz = panel.world[0]+uv@(panel.world[1:3]-panel.world[0])
    rgb = panel_color(panel,xyz,art)
    return Image.fromarray(rgb.reshape(h,w,3)),lo,hi


def arrange(shell, region):
    outline = shell.outline()
    if outline.geom_type!="Polygon" or outline.interiors:
        raise ValueError("The net must have one exterior cut.")
    pts = np.asarray(outline.exterior.coords)
    w,h = region[2]-region[0], region[3]-region[1]
    best = None
    for deg in range(-180,180):
        a = np.radians(deg)
        matrix = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        rotated = pts@matrix
        dim = np.ptp(rotated,axis=0)
        if dim[0]<=w and dim[1]<=h:
            score = dim[1]+abs(deg)*.0001
            if best is None or score<best[0]:
                offset = np.array(region[:2])+([w,h]-dim)/2-rotated.min(axis=0)
                best = score,matrix,offset
    if best is None:
        raise ValueError(f"Piece does not fit print region {region}.")
    return best[1:]


def draw_shell(pdf,shell,art,region):
    matrix,offset = arrange(shell,region)
    def placed(coords):
        return np.asarray(coords) @ matrix + offset
    for p in shell.panels:
        coords = placed(p.flat)
        image,lo,hi = raster(p,coords,art,10)
        pdf.saveState()
        pdf.clipPath(pdf_path(pdf,coords),stroke=0)
        pdf.drawImage(ImageReader(image),*lo,*(hi-lo))
        pdf.restoreState()
        if p.art=="neck":
            center = np.array([0, 2.5, NECK])
            weights = np.linalg.lstsq((p.world[1:3]-p.world[0]).T,center-p.world[0],rcond=None)[0]
            point = coords[0]+weights@(coords[1:3]-coords[0])
            caption(pdf,point[0],point[1]-.75,"КЛЕЙ",6,center=True)
    for points,note in shell.tabs:
        a,b,c,d = placed(points)
        center = (a+b+c+d)/4
        angle = (np.degrees(np.arctan2(*(b-a)[::-1]))+90)%180-90
        pdf.saveState()
        pdf.translate(*center)
        pdf.rotate(angle)
        caption(pdf,0,-.8,note,6.3,center=True)
        pdf.restoreState()
    pdf.setLineWidth(.23)
    pdf.drawPath(pdf_path(pdf,placed(shell.outline().exterior.coords)))
    for color,width in ((.95,.32),(.26,.15)):
        pdf.setStrokeGray(color)
        pdf.setLineWidth(width)
        pdf.setDash([1.1,1.0])
        for a,b in shell.folds:
            pdf.line(*placed(a),*placed(b))
    pdf.setDash()
    pdf.setStrokeGray(.14)


def sheet(path, shells, art):
    register_font()
    pdf = Canvas(str(path),pagesize=(210*mm,297*mm),pageCompression=1)
    pdf.setTitle("Котёнок в белых носочках")
    pdf.scale(mm,mm)
    pdf.setFillColorRGB(.17,.14,.18)
    caption(pdf,14,281,"Котёнок в белых носочках",17)
    caption(pdf,14,274,"2 детали  /  печать A4 при 100%",8)
    pdf.setLineWidth(.22)
    pdf.line(174,281,194,281)
    for x in (174,194):
        pdf.line(x,280,x,282)
    caption(pdf,184,276,"20 мм",7,center=True)
    draw_shell(pdf,shells[0],art,(13,147,197,268))
    draw_shell(pdf,shells[1],art,(13,42,197,145))
    caption(pdf,14,33,"Сборка",11)
    for y,text in [(26,"Вырежьте голову и туловище по внешним контурам. Согните по пунктиру."),
                   (20,"Загните лапки вперёд. Склейте боковые швы изнутри и заправьте язычки крышек."),
                   (14,"Приклейте голову к светлой метке на туловище. Совместите нос и середину грудки.")]:
        caption(pdf,14,y,text,8.5)
    pdf.showPage()
    pdf.save()


def preview(path,shells,art):
    # Orthographic depth buffer renders the actual nets folded in 3D.
    right = unit(np.array([.976,.22,0]))
    eye = unit(np.array([.22,-.976,.19]))
    up = np.cross(eye,right)
    axes = np.array([right,up])
    ppm = 10
    w,h = 780,820
    rgb = Image.new("RGB",(w,h),(246,241,233))
    shadow = Image.new("L",(w,h))
    ImageDraw.Draw(shadow).ellipse((205,668,641,751),fill=55)
    rgb.paste((105,76,77),mask=shadow.filter(ImageFilter.GaussianBlur(18)))
    rgb = np.array(rgb)
    depth = np.full((h,w),-np.inf)
    for idx,shell in enumerate(shells):
        for p in shell.panels:
            physical = p.world.copy()
            if idx==0:
                co,si = np.cos(TILT),np.sin(TILT)
                physical[:,[0,2]] = ((p.world[:,[0,2]]-[0,NECK]) @
                                      np.array([[co,si],[-si,co]]) + [0,NECK])
            coords = (physical @ axes.T)*ppm+[385,104]
            rel = coords[1:3]-coords[0]
            if abs(np.linalg.det(rel))<1e-8:
                continue
            lo,hi = np.floor(coords.min(axis=0)).astype(int),np.ceil(coords.max(axis=0)).astype(int)
            xx,yy = np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
            mask = Image.new("L",tuple(hi-lo+1))
            ImageDraw.Draw(mask).polygon([tuple(q) for q in coords-lo],fill=255)
            x,y = xx[np.asarray(mask)>0],yy[np.asarray(mask)>0]
            py = h-1-y
            valid = (x>=0)&(x<w)&(py>=0)&(py<h)
            x,y,py=x[valid],y[valid],py[valid]
            uv = (np.c_[x,y]-coords[0]) @ np.linalg.inv(rel)
            xyz = p.world[0]+uv@(p.world[1:3]-p.world[0])
            z = (physical[0]+uv@(physical[1:3]-physical[0]))@eye
            keep = z>=depth[py,x]
            normal = unit(np.cross(*(p.world[1:3]-p.world[0])))
            if normal@eye<0:
                normal=-normal
            light = .83+.19*max(0,normal@unit(np.array([-.45,-.78,.67])))
            rgb[py[keep],x[keep]] = np.clip(panel_color(p,xyz[keep],art)*light,0,255)
            depth[py[keep],x[keep]] = z[keep]
    Image.fromarray(rgb).resize((624,656),Image.Resampling.LANCZOS).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("photo","registration","output","preview"):
        parser.add_argument("--"+arg,type=Path,required=arg!="preview")
    args = parser.parse_args()
    paths = [p.resolve() for p in vars(args).values() if p]
    if len(paths)!=len(set(paths)):
        parser.error("Use distinct input and output paths.")
    shells = make_shells()
    art = kitten_art(args.photo,args.registration,shells[0])
    with NamedTemporaryFile(dir=args.output.parent,suffix=".pdf",delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        sheet(temporary,shells,art)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    if args.preview:
        preview(args.preview,shells,art)


if __name__=="__main__":
    main()
