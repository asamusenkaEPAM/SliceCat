"""White modular cat, polygon nets and persistent 3D-to-paper face mapping.

python scripts/reference_cat.py --output output/cat_base
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from rectpack import newPacker
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from shapely.geometry import Polygon
from shapely.ops import unary_union
import trimesh

from box_cat import register_font, caption, pdf_path


@dataclass
class Part:
    name: str
    vertices: np.ndarray
    faces: list
    flat: dict | None = None
    hinges: set | None = None
    tabs: dict | None = None
    seams: dict | None = None
    bounds: tuple | None = None


def solid(name, points):
    vertices = np.array(points, dtype=float)
    hull = ConvexHull(vertices)
    groups = defaultdict(set)
    for triangle, plane in zip(hull.simplices, hull.equations):
        groups[tuple(np.round(plane, 7))].update(triangle.tolist())
    faces = []
    for plane, ids in sorted(groups.items()):
        ids = np.array(sorted(ids))
        normal = np.array(plane[:3])
        origin = vertices[ids].mean(axis=0)
        u = vertices[ids[0]]-origin
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        delta = vertices[ids]-origin
        order = np.argsort(np.arctan2(delta@v, delta@u))
        faces.append(ids[order].tolist())
    return Part(name, vertices, faces)


def prism(name, low, high):
    return solid(name, np.vstack((low, high)))


def octagon(width, height, bevel):
    w, h, b = width/2, height/2, bevel
    return np.array([[-w+b,-h],[w-b,-h],[w,-h+b],[w,h-b],[w-b,h],[-w+b,h],[-w,h-b],[-w,-h+b]])


def wedge(name, x, width, y0, y1, height, top_back, top_inset=0):
    bottom = np.array([[x-width/2,y0,0],[x+width/2,y0,0],
                       [x+width/2,y1,0],[x-width/2,y1,0]])
    top = bottom.copy()
    top[:,0] = x + (top[:,0]-x)*(1-top_inset)
    top[:2,1] = top_back
    top[:,2] = height
    return prism(name,bottom,top)


def make_model():
    # All coordinates are millimetres. Front camera looks along +Y.
    outline = octagon(67,52,9)
    front = np.c_[outline[:,0]*.94,np.full(8,-26),outline[:,1]*.94+79]
    back = np.c_[outline[:,0],np.full(8,12),outline[:,1]+79]
    parts = [prism("Голова",front,back)]
    bottom = np.array([[-23,-16,0],[23,-16,0],[23,26,0],[-23,26,0]])
    top = np.array([[-17,-11,54],[17,-11,54],[17,16,54],[-17,16,54]])
    parts.append(prism("Туловище",bottom,top))
    for side,sign in (("Левое",-1),("Правое",1)):
        # Triangular wedge ears sit on the horizontal roof of the head.
        roof = 105
        x0,x1 = sorted((sign*9,sign*24))
        def roof_z(y):
            return 103.44+(y+26)*1.56/38
        parts.append(solid(side+" ухо",[[x0,-16,roof_z(-16)],[x1,-16,roof_z(-16)],
                          [sign*24,-16,126],[x0,-3,roof_z(-3)],[x1,-3,roof_z(-3)],[sign*24,-10,126]]))
    for side,sign in (("Левая",-1),("Правая",1)):
        foot=wedge(side+" передняя лапа",sign*16,17,-29,-16,30,-19,.10)
        # The rear wall follows the body's front wall, giving a flush glue joint.
        points=foot.vertices.copy()
        for j in (6,7):
            points[j,1]=-16+5*points[j,2]/54
        parts.append(solid(foot.name,points))
    for side,sign in (("Левое",-1),("Правое",1)):
        thigh=wedge(side+" бедро",sign*28.25,10.5,-5,24,29,2)
        points=thigh.vertices.copy()
        inner=np.isclose(points[:,0],sign*23)
        for j in np.flatnonzero(inner):
            points[j,0]=sign*(23-6*points[j,2]/54)
        parts.append(solid(thigh.name,points))
    start,end = np.array([8.,21,18]),np.array([31.,34,91])
    axis = end-start
    axis /= np.linalg.norm(axis)
    u = np.cross(axis,[0,1,0])
    u /= np.linalg.norm(u)
    v = np.cross(axis,u)
    angles = np.arange(5)*2*np.pi/5
    ring = np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v
    parts.append(prism("Хвост",start+6.5*ring,end+5*ring))
    # Rotate the head and attached ears together until its underside sits flush
    # on the horizontal neck. This preserves all polygon lengths and angles.
    angle=np.arctan2(1.56,38)
    co,si=np.cos(angle),np.sin(angle)
    for i in (0,2,3):
        yz=parts[i].vertices[:,1:]-[-26,54.56]
        parts[i].vertices[:,1:]=yz@np.array([[co,si],[-si,co]])+[-26,54]
    return parts


def face_edges(ids):
    return list(zip(ids, ids[1:]+ids[:1]))


def topology(part):
    sides = defaultdict(list)
    for f, face in enumerate(part.faces):
        for a,b in face_edges(face):
            sides[tuple(sorted((a,b)))].append(f)
    if any(len(pair)!=2 for pair in sides.values()):
        raise ValueError("Each component must be a closed solid.")
    return sides


def place(part, face, parent=None, edge=None):
    ids = part.faces[face]
    if edge is None:
        a,b = ids[:2]
        p,q = np.zeros(2),np.array([np.linalg.norm(part.vertices[b]-part.vertices[a]),0])
    else:
        a,b = next((a,b) for a,b in face_edges(ids) if tuple(sorted((a,b)))==edge)
        p,q = parent[a],parent[b]
    origin = part.vertices[a]
    u = part.vertices[b]-origin
    u /= np.linalg.norm(u)
    xyz = part.vertices[ids]
    normal = np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
    normal /= np.linalg.norm(normal)
    v = np.cross(normal,u)
    direction = (q-p)/np.linalg.norm(q-p)
    left = np.array([-direction[1],direction[0]])
    delta = xyz-origin
    xy = p+np.outer(delta@u,direction)+np.outer(delta@v,left)
    result = dict(zip(ids,xy))
    result[a],result[b] = p,q
    return result


def polygon(triangle):
    return Polygon(list(triangle.values()))


def add_tabs(part, sides, flat, hinges):
    occupied = [polygon(f) for f in flat.values()]
    tabs, seams = {}, {}
    for edge, pair in sorted(sides.items()):
        if edge in hinges:
            continue
        seams[edge] = len(seams)+1
        candidate = None
        for depth in (5.5,4,3,2):
            for f in pair:
                a,b = next((a,b) for a,b in face_edges(part.faces[f]) if tuple(sorted((a,b)))==edge)
                p,q = flat[f][a],flat[f][b]
                u = (q-p)/np.linalg.norm(q-p)
                n = np.array([u[1],-u[0]])
                inset = min(1.6,np.linalg.norm(q-p)*.12)
                taper = min(depth,np.linalg.norm(q-p)*.26)
                points = np.array([p+inset*u,q-inset*u,q+depth*n-(inset+taper)*u,
                                   p+depth*n+(inset+taper)*u])
                poly = Polygon(points)
                if all(poly.intersection(other).area<1e-7 for other in occupied):
                    candidate = f,points,poly
                    break
            if candidate:
                break
        if candidate is None:
            return None
        f,points,poly = candidate
        tabs[edge] = f,points
        occupied.append(poly)
    return tabs,seams


def unfold(part):
    sides = topology(part)
    rng = np.random.default_rng(47)
    for attempt in range(240):
        flat, hinges = {},set()
        root = attempt%len(part.faces)
        flat[root] = place(part,root)
        while len(flat)<len(part.faces):
            candidates = []
            for edge,(a,b) in sides.items():
                if (a in flat)==(b in flat):
                    continue
                parent,child = (a,b) if a in flat else (b,a)
                candidates.append((rng.random(),edge,parent,child))
            accepted = False
            for _,edge,parent,child in sorted(candidates):
                xy = place(part,child,flat[parent],edge)
                poly = polygon(xy)
                if any(poly.intersection(polygon(other)).area>1e-7 for other in flat.values()):
                    continue
                flat[child]=xy
                hinges.add(edge)
                accepted=True
                break
            if not accepted:
                break
        if len(flat)!=len(part.faces):
            continue
        result = add_tabs(part,sides,flat,hinges)
        if result is None:
            continue
        tabs,seams = result
        points = np.concatenate([*map(lambda f:np.array(list(f.values())),flat.values()),
                                 *[p for _,p in tabs.values()]])
        # Select an orientation that reduces the packed rectangle.
        choices=[]
        for degree in range(0,180,3):
            angle=np.radians(degree)
            matrix=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            moved=points@matrix
            w,h=np.ptp(moved,axis=0)
            if min(w,h)<176 and max(w,h)<235:
                choices.append((w*h,matrix))
        if not choices:
            continue
        _,matrix=min(choices,key=lambda c:c[0])
        part.flat={f:{i:xy@matrix for i,xy in coords.items()} for f,coords in flat.items()}
        part.tabs={e:(f,p@matrix) for e,(f,p) in tabs.items()}
        moved=points@matrix
        part.bounds=(*moved.min(axis=0),*moved.max(axis=0))
        part.hinges,part.seams=hinges,seams
        return
    raise ValueError(f"No collision-free one-piece net for {part.name}")


def packing(parts):
    pack=newPacker(rotation=True)
    sizes={}
    for i,p in enumerate(parts):
        w,h=np.ceil((np.array(p.bounds[2:])-p.bounds[:2])*100).astype(int)+800
        pack.add_rect(int(w),int(h),rid=i)
        sizes[i]=(w,h)
    pack.add_bin(18000,24400,count=len(parts))
    pack.pack()
    rects=pack.rect_list()
    if len(rects)!=len(parts):
        raise ValueError("Packing failed")
    return [(page,x/100+15,y/100+34,i,w!=sizes[i][0]) for page,x,y,w,h,i in rects]


def transform(part,x,y,rotated):
    bounds=np.array(part.bounds)
    height=bounds[3]-bounds[1]
    def convert(points):
        xy=np.array(points)-bounds[:2]
        if rotated:
            xy=np.stack((height-xy[...,1],xy[...,0]),axis=-1)
        return xy+[x+4,y+4]
    return convert


@dataclass
class NetLabel:
    text: str
    point: np.ndarray
    points: float
    angle: float
    bounds: Polygon


def net_labels(part, part_id, convert, colored=False):
    """Fit numbers in page coordinates, including the rotated nets."""
    labels = []

    def place_number(text, panel, edge=None, tab=False):
        region = Polygon(panel)
        center = panel.mean(axis=0)
        if edge is None:
            angles, positions, sizes = [0], [center], [11, 9, 8]
        else:
            p, q = edge
            tangent = (q-p) / np.linalg.norm(q-p)
            inward = np.array([-tangent[1], tangent[0]])
            mid = (p+q)/2
            if (center-mid) @ inward < 0:
                inward *= -1
            angle = np.degrees(np.arctan2(*tangent[::-1]))
            angles = [0, (angle+90) % 180 - 90]
            depths = [1.4, 1.1, 1.8] if tab else [1.7, 2.3, 1.25, 3]
            positions = [center] if tab else []
            positions.extend(mid + d*inward + shift*tangent
                             for shift in (0, .65, -.65, 1.3, -1.3) for d in depths)
            sizes = [5.5, 5, 4.5]
        for size in sizes:
            # Padded half extents of the Helvetica digits, in millimetres.
            w = stringWidth(text, 'Helvetica', size) / (2*mm) + .16
            h = .38*size/mm + .16
            corners = np.array([[-w,-h], [w,-h], [w,h], [-w,h]])
            for angle in angles:
                c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                offsets = corners @ [[c,s], [-s,c]]
                for point in positions:
                    bounds = Polygon(point + offsets)
                    if region.covers(bounds) and all(bounds.disjoint(x.bounds) for x in labels):
                        labels.append(NetLabel(text, point, size, angle, bounds))
                        return
        raise ValueError(f'No room for label {text} on {part.name}')

    sides = topology(part)
    if not colored:
        root = max(part.flat, key=lambda f: polygon(part.flat[f]).area)
        place_number(str(part_id), convert(list(part.flat[root].values())))
    for edge, number in part.seams.items():
        text = f'{part_id}.{number}'
        tab_face, points = part.tabs[edge]
        panel = convert(points)
        place_number(text, panel, panel[:2], tab=True)
        if not colored:
            mate = next(f for f in sides[edge] if f != tab_face)
            face = part.flat[mate]
            place_number(text, convert(list(face.values())), convert([face[v] for v in edge]))
    return labels


def draw_net(pdf,part,part_id,convert,texture=None):
    if texture is not None:
        for face in range(len(part.faces)):
            texture.draw(pdf,part_id-1,face,convert)
    polys=[polygon(f) for f in part.flat.values()]
    polys += [Polygon(p) for _,p in part.tabs.values()]
    union=unary_union([p.buffer(1e-6,join_style=2) for p in polys]).buffer(-1e-6,join_style=2)
    if union.geom_type!="Polygon" or union.interiors:
        raise ValueError("Invalid net outline")
    pdf.setStrokeGray(.1)
    pdf.setLineWidth(.20)
    pdf.drawPath(pdf_path(pdf,convert(union.exterior.coords)))
    pdf.setDash([1.3,.85])
    pdf.setStrokeGray(.48)
    pdf.setLineWidth(.14)
    sides=topology(part)
    for edge in part.hinges:
        f=sides[edge][0]
        a,b=edge
        pdf.line(*convert(part.flat[f][a]),*convert(part.flat[f][b]))
    for edge,(f,points) in part.tabs.items():
        pdf.line(*convert(points[0]),*convert(points[1]))
    pdf.setDash()
    for label in net_labels(part, part_id, convert, colored=texture is not None):
        pdf.saveState()
        pdf.translate(*label.point)
        pdf.rotate(label.angle)
        pdf.setFont("Helvetica", label.points/mm)
        pdf.drawCentredString(0, -.35*label.points/mm, label.text)
        pdf.restoreState()


def joint_geometry(parts, parent, children, right, up):
    """Return the support panel and the overlap polygon and face IDs for each joint."""
    axes = np.array([right, up], dtype=float)
    camera = np.cross(*axes)
    support = parts[parent-1]
    for support_face, ids in enumerate(support.faces):
        panel = support.vertices[ids]
        normal = np.cross(panel[1]-panel[0], panel[2]-panel[0])
        normal /= np.linalg.norm(normal)
        if normal @ camera < .9:
            continue
        outline = Polygon(panel @ axes.T)
        contacts = {}
        for number in children:
            child = parts[number-1]
            for child_face, face in enumerate(child.faces):
                points = child.vertices[face]
                if np.max(abs((points-panel[0]) @ normal)) > 1e-6:
                    continue
                patch = outline.intersection(Polygon(points @ axes.T))
                if patch.geom_type == 'Polygon' and patch.area > 1:
                    contacts[number] = (patch, child_face)
                    break
        if len(contacts) == len(children):
            return outline, support_face, contacts
    return None


def contact_loop(part, face, patch, right, up):
    """Lift the PDF diagram back onto the support plane, including its slope."""
    axes = np.array([right, up])
    camera = np.cross(right, up)
    a, b, c = part.vertices[part.faces[face][:3]]
    normal = np.cross(b-a, c-a)
    projected = np.asarray(patch.exterior.coords) @ axes
    heights = (a-projected) @ normal / (camera @ normal)
    return projected + heights[:, None]*camera


def joint_diagram(parts, parent, children, right, up):
    """Project the actual coplanar contact areas onto a named view of a panel."""
    geometry = joint_geometry(parts, parent, children, right, up)
    if geometry is None:
        return None
    outline, _, contacts = geometry
    return outline, {number: patch for number, (patch, _) in contacts.items()}


def assembly_specs():
    x, y, z = np.eye(3)
    # Each pair of axes gives screen right and up for the named view.
    return [
        ("Лапы · спереди", "Подошвы на одном уровне", 2, [5, 6], x, z),
        ("Левое бедро", "Мордочка справа", 2, [7], -y, z),
        ("Правое бедро", "Мордочка слева", 2, [8], y, z),
        ("Голова · снизу", "Край мордочки вверху", 1, [2], x, -y),
        ("Уши · сверху", "Мордочка внизу", 1, [3, 4], x, y),
        ("Хвост · сзади", "Скошенный торец к спине", 2, [9], -x, z),
    ]


def assembly_views(parts):
    views = []
    for title, hint, parent, children, right, up in assembly_specs():
        diagram = joint_diagram(parts, parent, children, right, up)
        if diagram is None:
            return []  # Older snapshots may lack flush joints.
        views.append((title, hint, *diagram))
    return views


def draw_assembly(pdf, views, preview_path, height, head_width):
    pdf.saveState()
    pdf.setFillColorRGB(.10, .22, .24)
    caption(pdf, 15, 278, "Сборка кота", 19)
    caption(pdf, 113, 279, f"9 деталей   /   высота {height:.0f} мм   /   голова {head_width:.0f} мм", 9)
    pdf.setStrokeColorRGB(.56, .66, .66)
    pdf.setLineWidth(.25)
    pdf.line(15, 272, 195, 272)
    pdf.drawImage(ImageReader(str(preview_path)), 15, 204, 98, 61,
                  preserveAspectRatio=True, anchor='c')
    caption(pdf, 119, 258, "Подготовка", 12)
    lines = [
        "Вырежьте по сплошным линиям.",
        "Продавите пунктир тупым концом",
        "инструмента и согните бумагу.",
        "",
        "Соберите каждую деталь отдельно.",
        "Клапаны приклейте изнутри к рёбрам",
        "с теми же номерами на белой схеме.",
        "",
        "Поставьте туловище 2 широкой",
        "стороной вниз. Сначала примерьте",
        "остальные детали без клея.",
    ]
    for row, line in enumerate(lines):
        caption(pdf, 119, 250-row*4.45, line, 9)
    caption(pdf, 15, 192, "Куда приклеить детали", 13)
    caption(pdf, 15, 185, "Серым показаны места склейки. Цифра указывает, какую деталь приложить.", 9)
    for i, (title, hint, outline, contacts) in enumerate(views):
        x, y = 44 + 61*(i % 3), 147 - 71*(i // 3)
        pdf.saveState()
        pdf.setLineWidth(.22)
        pdf.line(x-29, y+32, x+29, y+32)
        caption(pdf, x, y+25, title, 10, center=True)
        low, high = np.asarray(outline.bounds).reshape(2, 2)
        scale = min(np.array([47., 38.]) / (high-low))
        offset = [x, y+1] - scale*(high+low)/2
        pdf.setStrokeColorRGB(.12, .23, .25)
        pdf.setLineWidth(.35)
        border = np.array(outline.exterior.coords)*scale + offset
        pdf.drawPath(pdf_path(pdf, border))
        for number, patch in contacts.items():
            pdf.setFillGray(.78)
            pdf.setLineWidth(.22)
            pdf.drawPath(pdf_path(pdf, np.array(patch.exterior.coords)*scale + offset), fill=1)
            px, py = np.array(patch.centroid.coords[0])*scale + offset
            pdf.setFillGray(.08)
            caption(pdf, px, py-1.25, str(number), 10, center=True)
        pdf.setFillColorRGB(.16, .27, .29)
        caption(pdf, x, y-24, hint, 8.5, center=True)
        pdf.restoreState()
    pdf.line(15, 43, 195, 43)
    caption(pdf, 15, 35, "Низ головы приклейте к шее. Уши разверните острыми краями наружу, хвост направьте вверх.", 9)
    caption(pdf, 15, 29, "Левую и правую стороны определяйте по виду спереди. Схемы показаны в разном масштабе.", 8.5)
    pdf.restoreState()


def export_pdf(path,parts,placements,preview_path,texture=None,assembly_verified=True):
    register_font()
    pdf=Canvas(str(path),pagesize=(210*mm,297*mm))
    page_count=max(p[0] for p in placements)+1
    for page in range(page_count):
        pdf.scale(mm,mm)
        caption(pdf,15,284,"Ваш кот · цветная модель" if texture else "Кот · базовая модель",16)
        caption(pdf,15,277,f"Лист {page+1} / {page_count}   ·   A4 при 100%   ·   единицы — мм",8)
        pdf.setLineWidth(.2)
        pdf.line(174,283,194,283)
        caption(pdf,184,278,"20 мм",6,center=True)
        for pn,x,y,i,rotated in placements:
            if pn==page:
                draw_net(pdf,parts[i],i+1,transform(parts[i],x,y,rotated),texture)
        caption(pdf,15,25,"Сплошная линия — рез. Пунктир — сгиб. Склейте одинаковые номера.",8)
        caption(pdf,15,19,"Соберите 9 деталей. 1 — голова, 2 — тело, 3–4 — уши, 5–6 — лапы,",8)
        caption(pdf,15,13,"7–8 — бёдра, 9 — хвост. Места соединения деталей показаны на схеме сборки.",8)
        pdf.showPage()
    pdf.scale(mm,mm)
    height = np.ptp(np.concatenate([p.vertices for p in parts])[:, 2])
    head_width = np.ptp(parts[0].vertices[:, 0])
    views = assembly_views(parts)
    if views:
        draw_assembly(pdf, views, preview_path, height, head_width)
    else:
        caption(pdf,15,282,"Сборка базовой модели",17)
        caption(pdf,15,274,f"Высота {height:.0f} мм. Ширина головы {head_width:.0f} мм. Девять объёмных деталей.",9)
        with Image.open(preview_path) as im:
            width,height=im.size
        pdf.drawImage(ImageReader(str(preview_path)),19,134,86,86*height/width)
        for i,part in enumerate(parts):
            caption(pdf,115,245-i*9,f"{i+1}. {part.name}",9)
        instructions=[
            "1. Вырежьте все детали. Продавите линии сгиба тупым инструментом.",
            "2. Соберите каждую деталь, подклеивая клапаны с изнанки к парным номерам.",
            "3. Поставьте тело широкой стороной вниз. Узкий верх служит шеей.",
            "4. Приклейте лапы 5–6 спереди по краям, плоскими подошвами на стол.",
            "5. Приклейте бёдра 7–8 к бокам тела, сдвинув их назад.",
            "6. Приклейте голову нижней гранью к шее. Большая грань — мордочка.",
            "7. Уши 3–4 приклейте основаниями к крыше головы, острыми краями наружу.",
            "8. Хвост 9 закрепите нижней частью сбоку сзади, свободным концом вверх.",
            "Сначала примерьте детали без клея по изображению и проверьте опору лап.",
        ]
        for i,line in enumerate(instructions):
            caption(pdf,15,115-i*9,line,9)
    footer = ("Пары номеров смотрите на белой схеме cat_base.pdf. Положение деталей совпадает."
              if texture else ("Форма проверена пробной бумажной сборкой в проекте. Печатайте в масштабе 100%."
                               if assembly_verified else "Новый прототип: нужна пробная сборка. Печатайте в масштабе 100%."))
    caption(pdf,15,19,footer,8)
    pdf.showPage()
    pdf.save()


def mesh_for(part):
    triangles=[]
    for face in part.faces:
        triangles.extend((face[0],face[i],face[i+1]) for i in range(1,len(face)-1))
    return trimesh.Trimesh(vertices=part.vertices,faces=triangles,process=False)


def preview(path,parts):
    # Depth sorted polygon rendering gives a true white 3D view of these solids.
    camera=np.array([.58,-1,.37])
    camera/=np.linalg.norm(camera)
    right=np.cross([0,0,1],camera)
    right/=np.linalg.norm(right)
    up=np.cross(camera,right)
    axes=np.array([right,-up])
    projected=np.concatenate([p.vertices@axes.T for p in parts])
    minimum,maximum=projected.min(0),projected.max(0)
    scale=5.3
    width,height=np.ceil((maximum-minimum)*scale+[80,90]).astype(int)
    out=Image.new("RGB",(width*2,height*2),(242,239,234))
    draw=ImageDraw.Draw(out)
    faces=[]
    for part_id,p in enumerate(parts):
        for ids in p.faces:
            xyz=p.vertices[ids]
            normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
            normal/=np.linalg.norm(normal)
            if normal@camera<=0:
                continue
            faces.append(((xyz@camera).mean(),xyz,normal))
    light=np.array([-.4,-.7,1])
    light/=np.linalg.norm(light)
    for _,xyz,normal in sorted(faces,key=lambda f:f[0]):
        xy=((xyz@axes.T-minimum)*scale+[40,35])*2
        shade=int(np.clip(204+44*(normal@light),171,250))
        draw.polygon([tuple(q) for q in xy],fill=(shade,shade,shade+min(2,255-shade)),
                     outline=(158,158,158),width=1)
    out.resize((width,height),Image.Resampling.LANCZOS).save(path)


def export_mapping(path,parts,placements):
    records=[]
    for page,x,y,i,rotated in placements:
        p=parts[i]
        convert=transform(p,x,y,rotated)
        for f,ids in enumerate(p.faces):
            xyz=p.vertices[ids]
            normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
            normal/=np.linalg.norm(normal)
            records.append({"part":i+1,"name":p.name,"face":f,"page":page+1,
                            "normal":normal.tolist(),
                            "vertices_mm":p.vertices[ids].tolist(),
                            "paper_mm":convert([p.flat[f][v] for v in ids]).tolist()})
    path.write_text(json.dumps({"units":"mm","photo_front_axis":[0,-1,0],
                                "paper_origin":"bottom-left","faces":records},ensure_ascii=False,indent=2),encoding="utf-8")


def export_obj(path,parts,placements):
    """One group per physical component, with UVs in a vertical A4-page atlas."""
    count=max(p[0] for p in placements)+1
    mapping={i:(page,transform(parts[i],x,y,rot)) for page,x,y,i,rot in placements}
    lines=["# Millimetres. UV atlas is 210 x (297 * number_of_net_pages)."]
    vertex_base,uv_base=1,1
    for i,p in enumerate(parts):
        page,convert=mapping[i]
        lines.append(f"g part_{i+1}")
        lines.extend("v "+" ".join(f"{x:.9f}" for x in vertex) for vertex in p.vertices)
        for f,ids in enumerate(p.faces):
            xy=convert([p.flat[f][v] for v in ids])
            lines.extend(f"vt {x/210:.9f} {(page*297+y)/(count*297):.9f}" for x,y in xy)
            lines.append("f "+" ".join(f"{v+vertex_base}/{uv_base+j}" for j,v in enumerate(ids)))
            uv_base+=len(ids)
        vertex_base+=len(p.vertices)
    path.write_text("\n".join(lines)+"\n",encoding="ascii")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/cat_base"))
    args=parser.parse_args()
    parts=make_model()
    for p in parts:
        unfold(p)
    placements=packing(parts)
    prefix=args.output
    preview(prefix.with_suffix(".png"),parts)
    export_pdf(prefix.with_suffix(".pdf"),parts,placements,prefix.with_suffix(".png"))
    export_mapping(prefix.with_suffix(".json"),parts,placements)
    export_obj(prefix.with_suffix(".obj"),parts,placements)
    print(f"{len(parts)} components, {sum(len(p.faces) for p in parts)} polygon faces, "
          f"{max(p[0] for p in placements)+1} sheets")


if __name__=="__main__":
    main()
