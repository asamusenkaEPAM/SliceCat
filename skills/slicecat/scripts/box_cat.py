"""One-sheet photo papercraft. Two continuous nets, three glue joints."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


HEAD = (47, 34, 38)  # width, depth, height in mm
BODY = (40, 41, 34)
EAR_H, EAR_W, EAR_INSET = 13, 14, 3
PPM = 12


def rectangle(x, y, w, h):
    return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]


def ear_shape(side):
    x = EAR_INSET if side == "left" else HEAD[0]-EAR_INSET-EAR_W
    tip = 2.5 if side == "left" else EAR_W-2.5
    return [(x, 0), (x+EAR_W, 0), (x+tip, EAR_H)]


def textures(photo, registration):
    config = json.loads(registration.read_text(encoding="utf-8-sig"))
    marks = config["landmarks"]
    with Image.open(photo) as source:
        im = ImageOps.exif_transpose(source).convert("RGBA")
    fur = im.crop(tuple(config["fur_patch"])).convert("RGB")
    if "outline" in config:
        outline = Image.new("L", im.size)
        ImageDraw.Draw(outline).polygon([tuple(v) for v in config["outline"]], fill=255)
        alpha = np.minimum(np.asarray(outline), np.asarray(im.getchannel("A")))
        im.putalpha(Image.fromarray(alpha))
    base = fur.resize(im.size, Image.Resampling.BICUBIC)
    base.paste(im, mask=im.getchannel("A"))

    def crop(bounds, size):
        return base.resize(tuple(i*PPM for i in size), Image.Resampling.LANCZOS,
                           box=tuple(np.clip(bounds, [0, 0, 0, 0], [*base.size, *base.size])))

    lx, rx = marks["left_cheek"][0], marks["right_cheek"][0]
    top, chin = marks["forehead"][1], marks["chin"][1]
    # Keep the face in one undivided panel with enough room below the whiskers.
    art = {"face": crop([lx, top, rx, chin+(chin-top)*0.065], (HEAD[0], HEAD[2]))}
    for side in ("left", "right"):
        outer, inner = marks[side+"_ear_base"], marks[side+"_ear_inner"]
        triangle = ear_shape(side)
        local = np.array([[x-triangle[0][0], EAR_H-y, 1] for x, y in triangle])
        source = np.array([outer, inner, marks[side+"_ear"]])
        if side == "right":
            source[[0, 1]] = source[[1, 0]]
        local[:, :2] *= PPM
        affine = np.linalg.solve(local, source).T
        art[side+"_ear"] = base.transform((EAR_W*PPM, EAR_H*PPM), Image.Transform.AFFINE,
                                          affine.ravel(), Image.Resampling.BICUBIC)
    shoulder_l, shoulder_r = marks["left_shoulder"], marks["right_shoulder"]
    hips = (marks["left_hip"][1] + marks["right_hip"][1])/2
    chest = crop([shoulder_l[0], chin, shoulder_r[0], hips], (BODY[0], BODY[2]))
    for side, rect in config.get("paw_patches", {}).items():
        width, height = 18*PPM, 11*PPM
        paw = crop(rect, (18, 11))
        yy, xx = np.mgrid[:height, :width]
        blend = np.minimum.reduce([yy/(4*PPM), (xx+1)/PPM, (width-xx)/PPM])
        mask = Image.fromarray((255*np.clip(blend, 0, 1)).astype("uint8"))
        chest.paste(paw, (0 if side == "left" else chest.width-width, chest.height-height), mask)
    art["chest"] = chest
    # Sample the flank where the photograph contains a larger field of coat.
    # Transparent pixels in cropped corners already carry the fallback fur.
    w = shoulder_r[0] - shoulder_l[0]
    flank = crop([shoulder_r[0]-.24*w, shoulder_r[1], shoulder_r[0]-.035*w, hips],
                 (BODY[1], BODY[2]))
    art["flank"] = flank
    art["other_flank"] = ImageOps.mirror(flank)
    art["fur"] = Image.blend(fur.resize((400, 400), Image.Resampling.BICUBIC),
                             flank.resize((400, 400)), 0.35)
    return art


class Net:
    def __init__(self):
        self.pieces = []
        self.folds = []
        self.notes = []

    def add(self, points, texture=None):
        self.pieces.append((Polygon(points), texture))

    def fold(self, x1, y1, x2, y2):
        self.folds.append(((x1, y1), (x2, y2)))

    def lid(self, x, y, w, d, sign):
        self.add(rectangle(x, y, w, sign*d), "fur")
        self.fold(x, y, x+w, y)
        end = y + sign*d
        self.add([(x, end), (x+w, end), (x+w-2, end+sign*9), (x+2, end+sign*9)])
        self.fold(x, end, x+w, end)
        self.notes.append((x+w/2, end+sign*4.5, "ВНУТРЬ", 0))


def make_net(head):
    w, d, h = HEAD if head else BODY
    net = Net()
    x = 0
    for width, texture in ((d, "other_flank"), (w, "face" if head else "chest"),
                           (d, "flank"), (w, "fur")):
        points = rectangle(x, 0, width, h)
        if texture == "chest":
            mid = x+w/2
            points[1:1] = [(mid-3.5, 0), (mid-2.5, 7), (mid+2.5, 7), (mid+3.5, 0)]
        net.add(points, texture)
        if x:
            net.fold(x, 0, x, h)
        x += width
    net.add([(x, 0), (x+7, 3), (x+7, h-3), (x, h)])
    net.fold(x, 0, x, h)
    net.notes.append((x+3.5, h/2, "КЛЕЙ", 90))
    # Back-hinged roof, with a full-width friction tuck on the front edge.
    back = 2*d + w
    net.lid(back, h, w, d, 1)
    if head:
        net.lid(d, 0, w, d, -1)
        for side in ("left", "right"):
            net.add([(d+x, h+y) for x, y in ear_shape(side)], side+"_ear")
    else:
        # Only the covered portion of the roof is marked. Fronts align flush.
        net.glue_area = box(back+2, h+d-HEAD[1]+2, back+w-2, h+d-2)
    return net


def pdf_path(pdf, points):
    path = pdf.beginPath()
    path.moveTo(*points[0])
    for p in points[1:]:
        path.lineTo(*p)
    path.close()
    return path


def caption(pdf, x, y, text, pt, *, center=False):
    pdf.setFont("CatSans", pt/mm)
    (pdf.drawCentredString if center else pdf.drawString)(x, y, text)


def draw_net(pdf, net, art, x, y):
    pdf.saveState()
    pdf.translate(x, y)
    for poly, texture in net.pieces:
        if texture is None:
            continue
        x0, y0, x1, y1 = poly.bounds
        pdf.saveState()
        pdf.clipPath(pdf_path(pdf, list(poly.exterior.coords)), stroke=0)
        pdf.drawImage(ImageReader(art[texture]), x0, y0, x1-x0, y1-y0)
        pdf.restoreState()
    if hasattr(net, "glue_area"):
        poly = net.glue_area
        pdf.setFillColorRGB(.94, .93, .90)
        pdf.drawPath(pdf_path(pdf, list(poly.exterior.coords)), fill=1, stroke=0)
        center = poly.centroid
        pdf.setFillGray(.2)
        caption(pdf, center.x, center.y-1, "КЛЕЙ · ДЛЯ ГОЛОВЫ", 7, center=True)
    outline = unary_union([p for p, _ in net.pieces])
    pdf.setStrokeGray(.08)
    pdf.setLineWidth(.22)
    pdf.drawPath(pdf_path(pdf, list(outline.exterior.coords)))
    for color, width in ((.96, .38), (.21, .17)):
        pdf.setStrokeGray(color)
        pdf.setLineWidth(width)
        pdf.setDash([1.35, .95])
        for a, b in net.folds:
            pdf.line(*a, *b)
    pdf.setDash()
    pdf.setFillGray(.20)
    for nx, ny, text, rot in net.notes:
        pdf.saveState()
        pdf.translate(nx, ny)
        pdf.rotate(rot)
        caption(pdf, 0, -.85, text, 6.3, center=True)
        pdf.restoreState()
    pdf.restoreState()


def register_font():
    for path in (Path("C:/Windows/Fonts/arial.ttf"),
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                 Path("/System/Library/Fonts/Supplemental/Arial.ttf")):
        if path.is_file():
            pdfmetrics.registerFont(TTFont("CatSans", str(path)))
            return
    raise ValueError("Для подписей требуется шрифт Arial или DejaVu Sans.")


def print_sheet(output, art):
    register_font()
    pdf = Canvas(str(output), pagesize=(210*mm, 297*mm), pageCompression=1)
    pdf.setTitle("Бумажный кот · две детали")
    pdf.scale(mm, mm)
    pdf.setFillGray(.10)
    caption(pdf, 16, 277, "Бумажный кот", 19)
    caption(pdf, 16, 270.5, "2 детали  ·  3 места склейки  ·  A4 при 100%", 8.5)
    pdf.setLineWidth(.20)
    pdf.line(173, 277, 193, 277)
    for x in (173, 193):
        pdf.line(x, 275.8, x, 278.2)
    caption(pdf, 183, 272, "20 мм", 7, center=True)
    for head, y, title in ((True, 184, "1. Голова"), (False, 47, "2. Туловище")):
        w, d, h = HEAD if head else BODY
        x = (210-2*(w+d)-7)/2
        caption(pdf, x, y+h+21, title, 10)
        draw_net(pdf, make_net(head), art, x, y)
    caption(pdf, 16, 32, "Вырежьте две детали по сплошному контуру. Согните по пунктиру рисунком наружу.", 9)
    caption(pdf, 16, 25.5, "Склейте каждый боковой шов. Закройте крышки, заправив язычки внутрь.", 9)
    caption(pdf, 16, 19, "Приклейте голову к светлому полю на туловище. Выровняйте мордочку над лапами", 9)
    caption(pdf, 16, 14, "по переднему краю. Уши остаются в одной плоскости с мордочкой.", 9)
    pdf.showPage()
    pdf.save()


def preview(output, art):
    # Parallel projection of the same panels used on the sheet. Coordinates are
    # (right, back, up). Paint visible planes in back-to-front order.
    scale = 8
    axis = np.array([[.91, .42, 0], [.13, -.28, -.95]]) * scale
    origin = np.array([340, 753])
    canvas = Image.new("RGB", (750, 840), (244, 241, 235))
    shadow = Image.new("L", canvas.size)
    ImageDraw.Draw(shadow).ellipse((182, 668, 670, 781), fill=66)
    canvas.paste((95, 83, 69), mask=shadow.filter(ImageFilter.GaussianBlur(20)))

    def plane(image, corners, boundary=None, shade=1.):
        a, b, c = np.asarray(corners) @ axis.T + origin
        source = np.array([[0, image.height], [image.width, image.height], [0, 0]])
        matrix = np.linalg.solve(np.column_stack(([a,b,c], np.ones(3))), source).T
        warped = ImageEnhance.Brightness(image).enhance(shade).transform(
            canvas.size, Image.Transform.AFFINE, matrix.ravel(), Image.Resampling.BICUBIC)
        polygon = [a, b, b+c-a, c] if boundary is None else np.asarray(boundary) @ axis.T + origin
        mask = Image.new("L", canvas.size)
        ImageDraw.Draw(mask).polygon([tuple(v) for v in polygon], fill=255)
        canvas.paste(warped, mask=mask)

    for head in (False, True):
        w, d, h = HEAD if head else BODY
        z = BODY[2] if head else 0
        l, r = -w/2, w/2
        plane(art["flank"], [(r,0,z),(r,d,z),(r,0,z+h)], shade=.83)
        plane(art["fur"], [(r,d,z+h),(l,d,z+h),(r,0,z+h)], shade=1.12)
        boundary = None
        if not head:
            boundary = [
                (l,0,0),(-3.5,0,0),(-2.5,0,7),(2.5,0,7),(3.5,0,0),(r,0,0),(r,0,h),(l,0,h)]
            # Interior visible through the gap between the front paws.
            ImageDraw.Draw(canvas).polygon([tuple(np.array(p) @ axis.T + origin) for p in
                [(-3.5,0,0),(-2.5,0,7),(2.5,0,7),(3.5,0,0)]], fill=(36,31,30))
        plane(art["face" if head else "chest"], [(l,0,z),(r,0,z),(l,0,z+h)], boundary)
        if head:
            for side in ("left","right"):
                ear = [(l+x,0,z+h+y) for x,y in ear_shape(side)]
                a,b,_ = ear
                plane(art[side+"_ear"], [a,b,(a[0],0,a[2]+EAR_H)], ear)
    canvas.resize((625,700), Image.Resampling.LANCZOS).save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, default=Path("cat_box.pdf"))
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.photo, args.registration, args.output, args.preview) if p]
    if len(set(paths)) != len(paths):
        parser.error("Use separate input and output paths.")
    art = textures(args.photo, args.registration)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".pdf", delete=False) as stream:
        temp = Path(stream.name)
    try:
        print_sheet(temp, art)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    if args.preview:
        preview(args.preview, art)


if __name__ == "__main__":
    main()
