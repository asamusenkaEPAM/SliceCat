"""Apply a registered pet photograph to the approved modular cat.

Geometry, cut contours, tabs and page placements come from reference_cat.
"""

from functools import lru_cache
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from reportlab.lib.utils import ImageReader
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates, distance_transform_edt, gaussian_filter

import reference_cat as base
from box_cat import pdf_path
from photo_texture import barycentric, grid, image_samples


def fur_tile(patch):
    """Blend overlapping crops on a periodic grid without mirroring markings."""
    rng = np.random.default_rng(47)
    h, w = patch.shape[:2]
    size = min(48, h // 2, w // 2)
    if size < 4:
        return np.broadcast_to(np.median(patch, axis=(0, 1)), (8, 8, 3)).astype("uint8")
    # A small sample's lighting gradient becomes a grid when tiled. Keep hair
    # detail while using the patch's overall tone on unseen surfaces.
    patch = patch.astype(float)
    smooth = gaussian_filter(patch, sigma=(size / 4, size / 4, 0))
    patch = np.clip(np.median(patch, axis=(0, 1)) + patch - smooth, 0, 255)
    step = size // 2
    period = 8 * step
    total = np.zeros((period, period, 3))
    weights = np.zeros((period, period))
    window = np.sin(np.pi * (np.arange(size) + .5) / size)**2
    weight = np.outer(window, window)
    for y in range(0, period, step):
        for x in range(0, period, step):
            sy = rng.integers(h - size + 1)
            sx = rng.integers(w - size + 1)
            indices = np.ix_((y + np.arange(size)) % period, (x + np.arange(size)) % period)
            total[indices] += patch[sy:sy+size, sx:sx+size] * weight[:, :, None]
            weights[indices] += weight
    return (total / weights[:, :, None]).astype("uint8")


class ReferenceTexture:
    def __init__(self, parts, photo, registration):
        self.parts = parts
        config = json.loads(registration.read_text(encoding="utf-8-sig"))
        with Image.open(photo) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        self.image = np.asarray(image)
        mask = Image.new("L", image.size, 255)
        if "outline" in config:
            mask.paste(0, (0, 0, *image.size))
            ImageDraw.Draw(mask).polygon([tuple(p) for p in config["outline"]], fill=255)
        distance = distance_transform_edt(np.pad(np.asarray(mask)>0,1))[1:-1,1:-1]
        self.mask = np.clip(distance/max(3,image.width*.032),0,1)
        x0, y0, x1, y1 = config["fur_patch"]
        self.fur = self.image[y0:y1, x0:x1]
        self.mean = np.median(self.fur.reshape(-1, 3), axis=0)
        self.coat = None
        if config.get("coat_texture"):
            coat_path = registration.parent / config["coat_texture"]
            with Image.open(coat_path) as coat:
                self.coat = np.asarray(coat.convert("RGB"))
            # Match the new material to the original unmarked coat, retaining
            # the generated individual hairs instead of averaging them away.
            source_level = np.percentile(self.coat.reshape(-1, 3), 70, axis=0)
            target_level = np.percentile(self.fur.reshape(-1, 3), 70, axis=0)
            self.coat_gain = np.clip(target_level / np.maximum(source_level, 1), .65, 1.8)
        self.paws = config.get("paw_patches", {})
        if self.coat is None:
            self.fallback = fur_tile(self.fur)
        self.maps = {}
        for component, region in config["model_surfaces"].items():
            self.maps[int(component)] = LinearNDInterpolator(
                np.asarray(region["model_xz"]), np.asarray(region["photo_xy"]))
        self.ears = {}
        marks = config["landmarks"]
        for i, side in ((2, "left"), (3, "right")):
            xyz = parts[i].vertices[:3][:, [0, 2]]
            ends = [marks[side+"_ear_base"], marks[side+"_ear_inner"]]
            if side == "right":
                ends.reverse()
            self.ears[i] = np.linalg.solve(
                np.column_stack((xyz, np.ones(3))),
                np.asarray([*ends, marks[side+"_ear"]]))

    def colors(self, component, face, xyz):
        x, y, z = xyz.T
        part = self.parts[component]
        local = xyz-part.vertices.mean(axis=0)
        if component == 8:
            axis = part.vertices[5:].mean(axis=0)-part.vertices[:5].mean(axis=0)
            axis /= np.linalg.norm(axis)
            u = np.cross(axis,[0,1,0])
            u /= np.linalg.norm(u)
            local = local @ np.array([u,np.cross(axis,u),axis]).T
        sx,sy,sz = local.T
        fabric = self.coat if self.coat is not None else self.fallback
        period = 44 if self.coat is not None else 32
        def material(tile):
            uv = tile % 1
            return image_samples(fabric,uv*(np.array(fabric.shape[1::-1])-1)).astype(float)
        radius = np.ptp(part.vertices[:,:2],axis=0)/2
        if component == 8:
            radius = np.array([6.,6.])
        nx,ny = sx/radius[0],sy/radius[1]
        circumference = 2*np.pi*np.sqrt(np.mean(radius**2))
        repeats = max(1,round(circumference/period))
        angle = np.arctan2(ny,nx)/(2*np.pi)
        wrap = material(np.column_stack((angle*repeats,-sz/period)))
        cap = material(np.column_stack((sx,sy))/period)
        t = np.clip((np.hypot(nx,ny)-.48)/.48,0,1)
        colors = cap+(wrap-cap)*(t*t*(3-2*t))[:,None]
        if self.coat is not None:
            colors *= self.coat_gain
        front = part.vertices[:,1].min()
        depth = np.ptp(part.vertices[:,1])
        transition = np.clip((y-front)/max(.65*depth,1),0,1)
        blend = 1-transition**2*(3-2*transition)
        side = {4:"left",5:"right"}.get(component)
        if component in self.ears:
            uv = np.column_stack((x,z,np.ones(len(x)))) @ self.ears[component]
        elif side in self.paws:
            x0,y0,x1,y1 = self.paws[side]
            u = (x-part.vertices[:,0].min())/np.ptp(part.vertices[:,0])
            v = 1-z/np.ptp(part.vertices[:,2])
            uv = np.column_stack((x0+u*(x1-x0-1),y0+v*(y1-y0-1)))
            blend *= np.clip((33-z)/8,0,1)
        elif component in self.maps:
            uv = self.maps[component](np.column_stack((x,z)))
            if component == 0:
                radius = np.hypot(x/32,(z-79)/25)
                t = np.clip((1.14-radius)/.30,0,1)
                blend *= t*t*(3-2*t)
            elif component == 1:
                t = np.clip((1.04-np.abs(x)/(23-6*np.clip(z/54,0,1)))/.30,0,1)
                blend *= t*t*(3-2*t)*np.clip((z+3)/24,0,1)
                # Fade the bib before the projection ends at the shoulder plane.
                # Its horizontal cap otherwise sits on the interpolation boundary.
                shoulder = np.clip((part.vertices[:, 2].max() - z) / 5, 0, 1)
                blend *= shoulder**2 * (3 - 2 * shoulder)
        else:
            return np.clip(colors,0,255).astype("uint8")
        valid = np.isfinite(uv).all(axis=1)
        uv = np.nan_to_num(uv)
        opacity = map_coordinates(self.mask, [uv[:, 1], uv[:, 0]], order=1,
                                  mode="constant", cval=0)
        blend *= opacity*valid
        colors = colors*(1-blend[:, None])+image_samples(self.image, uv)*blend[:, None]
        return np.clip(colors, 0, 255).astype("uint8")

    def bitmap(self, component, face, coords, density=10):
        part = self.parts[component]
        world = part.vertices[part.faces[face]]
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        target_size = np.maximum(2, np.ceil((hi-lo)*density).astype(int))
        width, height = target_size*2
        pixels = (grid(0, 0, width, height)+.5)/[width, height]
        xy = lo+pixels*(hi-lo)
        xy[:, 1] = hi[1]-pixels[:, 1]*(hi[1]-lo[1])
        weights = barycentric(xy, coords[:3])
        xyz = weights @ world[:3]
        image = Image.fromarray(self.colors(component, face, xyz).reshape(height, width, 3))
        image = image.resize(tuple(target_size), Image.Resampling.LANCZOS)
        return image, lo, hi

    @lru_cache(maxsize=96)
    def face_map(self, component, face):
        part = self.parts[component]
        coords = np.array([part.flat[face][i] for i in part.faces[face]])
        image, lo, hi = self.bitmap(component, face, coords)
        return image, lo, hi, coords

    def draw(self, pdf, component, face, convert):
        image, lo, hi, coords = self.face_map(component, face)
        origin, u, v = convert([[0,0],[1,0],[0,1]])
        pdf.saveState()
        pdf.clipPath(pdf_path(pdf,convert(coords)),stroke=0)
        pdf.transform(*(u-origin),*(v-origin),*origin)
        pdf.drawImage(ImageReader(image),*lo,*(hi-lo))
        pdf.restoreState()

    def preview(self, path):
        views = []
        for yaw in (0,90,180):
            a,b = np.radians([yaw,6])
            right = np.array([np.cos(a),np.sin(a),0])
            camera = np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
            axes = np.array([right,-np.cross(camera,right)])
            projected = [p.vertices@axes.T*4 for p in self.parts]
            all_xy = np.concatenate(projected)
            offset = 12-all_xy.min(axis=0)
            width,height = np.ceil(np.ptp(all_xy,axis=0)+24).astype(int)
            pixels = np.full((height,width,3),[242,239,234],dtype=np.uint8)
            depth = np.full((height,width),-np.inf)
            for component,part in enumerate(self.parts):
                for face,ids in enumerate(part.faces):
                    coords = projected[component][ids]+offset
                    if abs(np.linalg.det(coords[1:3]-coords[0])) < 1e-7:
                        continue
                    image,lo,hi,paper = self.face_map(component,face)
                    for i in range(1,len(ids)-1):
                        idx = [0,i,i+1]
                        triangle = coords[idx]
                        low = np.floor(triangle.min(axis=0)).astype(int)
                        high = np.ceil(triangle.max(axis=0)).astype(int)
                        xy = grid(*low,*(high-low))
                        w = barycentric(xy+.5,triangle)
                        inside = (w>=-1e-9).all(axis=1)
                        xx,yy = xy[inside].T
                        w = w[inside]
                        z = w@(part.vertices[np.array(ids)[idx]]@camera)
                        keep = z>depth[yy,xx]
                        xx,yy = xx[keep],yy[keep]
                        if not len(xx):
                            continue
                        uv = (w[keep]@paper[idx]-lo)/(hi-lo)
                        uv[:,1] = 1-uv[:,1]
                        pixels[yy,xx] = image_samples(np.asarray(image),uv*image.size-.5)
                        depth[yy,xx] = z[keep]
            view = Image.fromarray(pixels)
            views.append(view)
        result = Image.new("RGB", (sum(v.width for v in views), max(v.height for v in views)), (242,239,234))
        x = 0
        for view in views:
            result.paste(view, (x, result.height-view.height))
            x += view.width
        result.save(path)


def viewer_assembly(parts, placements):
    """Use the print layout and the same physical contact polygons as the PDF."""
    pages = {i: page+1 for page, _, _, i, _ in placements}
    records = [dict(name=part.name, page=pages[i]) for i, part in enumerate(parts)]
    for _, _, parent, children, right, up in base.assembly_specs():
        for child in children:
            # The body stays at the origin while the head moves down onto it.
            moving, fixed = (1, 2) if child == 2 else (child, parent)
            record = records[moving-1]
            record['support'] = fixed
            geometry = base.joint_geometry(parts, parent, [child], right, up)
            if geometry is None:
                continue  # Some older designs have no flush glue surface.
            _, face, patches = geometry
            loop = base.contact_loop(parts[parent-1], face, patches[child][0], right, up)
            record['contact'] = np.round(loop[:-1], 7).tolist()
    return records


def viewer_nets(parts, placements):
    """A4 coordinates for the interactive white scheme, in OBJ face order."""
    sheets = [None] * len(parts)
    for page, x, y, i, rotated in placements:
        part = parts[i]
        convert = base.transform(part, x, y, rotated)

        def paper(points):
            # Flip PDF's bottom-left origin into SVG's top-left frame.
            return np.round(convert(points) * [1, -1] + [0, 297], 5).tolist()

        faces = [paper([part.flat[f][v] for v in ids]) for f, ids in enumerate(part.faces)]
        sides = base.topology(part)

        def line(face, edge):
            return paper([part.flat[face][v] for v in edge])

        folds = [line(sides[e][0], e) for e in sorted(part.hinges)]
        seams = []
        for edge, number in part.seams.items():
            face, tab = part.tabs[edge]
            mate = next(f for f in sides[edge] if f != face)
            seams.append(dict(number=f'{i+1}.{number}', faces=[face, mate], tab=paper(tab),
                              base=line(face, edge), edge=line(mate, edge)))
        labels = [dict(text=label.text, point=np.round(label.point*[1, -1]+[0, 297], 5).tolist(),
                       angle=round(-float(label.angle), 5), size=round(label.points*25.4/72, 5))
                  for label in base.net_labels(part, i+1, convert)]
        sheets[i] = dict(faces=faces, folds=folds, seams=seams, labels=labels,
                         origin=paper([0, 0]), rotated=bool(rotated))
    return sheets


def viewer(path, texture, source_html, model_obj=Path("output/cat_base.obj"), *, placements=None):
    """Replace flat fills with locally embedded affine textures on each polygon."""
    data = []
    for component, part in enumerate(texture.parts):
        for face, ids in enumerate(part.faces):
            coords = np.array([part.flat[face][i] for i in ids])
            image, lo, hi, coords = texture.face_map(component, face)
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            data.append({"xy": coords.tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
                         "src": "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()})
    if placements is None:
        placements = base.packing(texture.parts)
    write_viewer(path, source_html, model_obj, texture.parts, placements, data)


def write_viewer(path, source_html, model_obj, parts, placements, data):
    """Package the model, optional painted faces and viewer scripts in one file."""
    html = source_html.read_text(encoding="utf-8")
    current_obj = json.dumps(model_obj.read_text(encoding="utf-8")).replace('<', r'\u003c')
    html = re.sub(r"const obj = .*?;\r?\n",
                  lambda _: "const obj = "+current_obj+";\n", html, count=1)
    if 'const assemblyData = ' in html:
        assembly = json.dumps(viewer_assembly(parts, placements), ensure_ascii=False)
        # Snapshots may contain custom names. Keep all metadata inside its script.
        assembly = assembly.replace('<', r'\u003c')
        html = re.sub(r'const assemblyData = .*?;\r?\n',
                      lambda _: 'const assemblyData = '+assembly+';\n', html, count=1)
        html = html.replace('const textureData = [];', 'const textureData = '+json.dumps(data)+';')
        if 'const netData = ' in html:
            nets = json.dumps(viewer_nets(parts, placements), separators=(',', ':'))
            html = re.sub(r'const netData = .*?;\r?\n',
                          lambda _: 'const netData = '+nets+';\n', html, count=1)
        for name in ('texture_view.js', 'nets.js', 'viewer.js'):
            code = Path(__file__).with_name(name).read_text(encoding='utf-8')
            html = html.replace(f'<script src="../scripts/{name}"></script>', f'<script>\n{code}\n</script>')
        path.write_text(html, encoding='utf-8')
        return
    # Custom viewer templates from previous versions still use these insertion points.
    insertion = """
const textureData = __DATA__;
let redrawPending = false;
function scheduleTextureDraw() {
    if (redrawPending) return;
    redrawPending = true;
    requestAnimationFrame(()=>{ redrawPending=false; draw(); });
}
const textureImages = textureData.map(entry => {
    const im = new Image(); im.onload = scheduleTextureDraw; im.src = entry.src; return im;
});
faces.forEach((face,index) => face.texture = index);
"""
    # Face order in OBJ follows the same part/face order as the texture list.
    html = html.replace("let pointer = null;", insertion.replace("__DATA__", json.dumps(data))+"\nlet pointer = null;")
    renderer = Path(__file__).with_name("texture_view.js").read_text(encoding="utf-8")
    html = html.replace("function draw() {", renderer+"\nfunction draw() {")
    html = html.replace("    const ordered = faces.map", "    if (!colored) { drawTexture(projected); return; }\n    const ordered = faces.map")
    path.write_text(html, encoding="utf-8")


def generate(photo, registration, output, base_prefix, viewer_template):
    outputs = [output.with_suffix(suffix).resolve() for suffix in (".png", ".pdf", ".html")]
    if any(source.resolve() in outputs for source in (photo, registration)):
        raise ValueError("Input and output paths must differ.")
    parts = base.make_model()
    for part in parts:
        base.unfold(part)
    placements = base.packing(parts)
    # Freeze alignment to the assembled prototype before exporting any artwork.
    records = json.loads(base_prefix.with_suffix(".json").read_text(encoding="utf-8"))["faces"]
    if len(records) != sum(len(part.faces) for part in parts):
        raise ValueError("Base face count differs from the approved prototype.")
    placed = {i: (page, base.transform(parts[i], x, y, rotated))
              for page, x, y, i, rotated in placements}
    for entry in records:
        part = parts[entry["part"]-1]
        if not np.allclose(part.vertices[part.faces[entry["face"]]], entry["vertices_mm"]):
            raise ValueError("Base geometry differs from the approved prototype.")
        page, convert = placed[entry["part"]-1]
        points = convert([part.flat[entry["face"]][i] for i in part.faces[entry["face"]]])
        if page+1 != entry["page"] or not np.allclose(points, entry["paper_mm"]):
            raise ValueError("Page placements differ from the approved prototype.")
    texture = ReferenceTexture(parts, photo, registration)
    for component,part in enumerate(parts):
        for (a,b),(left,right) in base.topology(part).items():
            points = np.linspace(part.vertices[a],part.vertices[b],17)
            pixels = texture.colors(component,left,points)
            if not np.array_equal(pixels,texture.colors(component,right,points)):
                raise ValueError(f"Texture differs on shared edge {component}:{a}-{b}")
            # Check correspondence with the actual baked images, including paper orientation.
            samples = []
            for face in (left,right):
                bitmap,lo,hi,_ = texture.face_map(component,face)
                paper = np.linspace(part.flat[face][a],part.flat[face][b],len(points))
                uv = (paper-lo)/(hi-lo)
                uv[:,1] = 1-uv[:,1]
                samples.append(image_samples(np.asarray(bitmap), uv*bitmap.size-.5).astype(float))
            if np.mean(np.abs(samples[0]-samples[1])) > 22:
                raise ValueError(f"Baked texture differs on edge {component}:{a}-{b}")
    texture.preview(output.with_suffix(".png"))
    base.export_pdf(output.with_suffix(".pdf"), parts, placements, output.with_suffix(".png"), texture)
    viewer(output.with_suffix(".html"), texture, viewer_template, base_prefix.with_suffix(".obj"),
           placements=placements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/cat_personal"))
    parser.add_argument("--base", type=Path, default=Path("output/cat_base"))
    parser.add_argument("--viewer-template", type=Path, default=Path("output/cat_viewer.html"))
    args = parser.parse_args()
    generate(args.photo, args.registration, args.output, args.base, args.viewer_template)


if __name__ == "__main__":
    main()
