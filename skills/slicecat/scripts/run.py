"""Render a photograph on the bundled, assembly-tested cat template."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import Polygon

from color_reference import generate


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("left_ear", "right_ear", "left_ear_base", "right_ear_base",
            "left_ear_inner", "right_ear_inner", "forehead", "left_eye",
            "right_eye", "left_cheek", "right_cheek", "nose", "chin",
            "chest", "left_shoulder", "right_shoulder", "left_hip", "right_hip")


def registration_for(photo, annotation):
    with Image.open(photo) as image:
        width, height = ImageOps.exif_transpose(image).size
    config = json.loads(annotation.read_text(encoding="utf-8-sig"))
    marks = config.get("landmarks", {})
    for key in REQUIRED:
        point = np.asarray(marks.get(key, []), dtype=float)
        if (point.shape != (2,) or not np.isfinite(point).all()
                or not (0 <= point[0] < width and 0 <= point[1] < height)):
            raise ValueError(f"Missing or out-of-image landmark: {key}")
    for name, rect in {"fur_patch": config.get("fur_patch"),
                       **config.get("paw_patches", {})}.items():
        values = np.asarray(rect, dtype=float)
        if (values.shape != (4,) or not np.isfinite(values).all()
                or not (0 <= values[0] < values[2] <= width
                        and 0 <= values[1] < values[3] <= height)):
            raise ValueError(f"Invalid crop rectangle: {name}")
    outline = config.get("outline")
    if outline is None:
        raise ValueError("Outline is required to exclude the background.")
    points = np.asarray(outline, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Outline must contain finite [x, y] points.")
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Outline must be a simple polygon.")
    if (points.min(axis=0) < 0).any() or (points.max(axis=0) >= [width, height]).any():
        raise ValueError("Outline extends beyond the photograph.")
    if marks["left_eye"][0] >= marks["right_eye"][0]:
        raise ValueError("Left/right landmarks are named from the viewer's perspective.")

    # Translate photo-only annotations into canonical model landmarks.
    left, right = marks["left_cheek"][0], marks["right_cheek"][0]
    brow, chin = marks["forehead"][1], marks["chin"][1]
    span = chin-brow
    if right <= left or span <= 0:
        raise ValueError("Check forehead, chin and cheek landmark order.")
    eyes = np.asarray([marks["left_eye"], marks["right_eye"]], dtype=float)
    center = eyes.mean(axis=0)
    eye_vector = (eyes[1]-eyes[0])/24
    down = np.array([-eye_vector[1], eye_vector[0]])
    def face_position(point):
        delta = np.asarray(point)-center
        return [delta @ eye_vector / (eye_vector @ eye_vector),
                82 - delta @ down / (down @ down)]

    head_model = [[-34,53],[34,53],[-34,105],[34,105]]
    head_photo = [[left,chin],[right,chin],[left,brow],[right,brow]]
    for key, position in (("forehead",[0,103]), ("left_cheek",[-31,76]),
                          ("right_cheek",[31,76]), ("chin",[0,54])):
        head_model.append(position)
        head_photo.append(marks[key])
    for key in ("left_eye","right_eye","nose"):
        # Keep the local photograph rigid around each eye and the nose.
        for dx,dz in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
            photo_point = np.asarray(marks[key])+dx*eye_vector-dz*down
            if (photo_point>=0).all() and (photo_point<[width,height]).all():
                head_model.append(face_position(photo_point))
                head_photo.append(photo_point.tolist())
    head = {"model_xz":head_model, "photo_xy":head_photo}
    lx, rx = marks["left_shoulder"][0], marks["right_shoulder"][0]
    hips = (marks["left_hip"][1]+marks["right_hip"][1])/2
    if hips <= chin or rx <= lx:
        raise ValueError("Check shoulder/hip order for a frontal photograph.")
    # One isotropic photo scale across the bib. Stop at the visible crop.
    scale = min(np.linalg.norm(eye_vector), (rx-lx)/50, (hips-chin)/54)
    cx, cy = marks["chest"]
    cx = float(np.clip(cx,lx+25*scale,rx-25*scale))
    cy = float(np.clip(cy,chin+22*scale,hips-32*scale))
    corners = [[-25,0],[25,0],[-25,54],[25,54]]
    body = {"model_xz":corners, "photo_xy":[[cx+x*scale,cy+(32-z)*scale] for x,z in corners]}
    surfaces = config.get("model_surfaces", {"0": head, "1": body})
    for component, region in surfaces.items():
        model = np.asarray(region.get("model_xz", []), dtype=float)
        photo_points = np.asarray(region.get("photo_xy", []), dtype=float)
        if (component not in ("0", "1", "4", "5") or model.ndim != 2
                or model.shape[1] != 2 or len(model) < 3
                or photo_points.shape != model.shape
                or not np.isfinite(model).all() or not np.isfinite(photo_points).all()
                or (photo_points.min(axis=0) < 0).any()
                or (photo_points.max(axis=0) >= [width, height]).any()
                or np.linalg.matrix_rank(np.column_stack((model, np.ones(len(model))))) < 3):
            raise ValueError(f"Invalid model_surfaces entry: {component}")
    config["model_surfaces"] = surfaces
    return config


def overlay(photo, config, path):
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    points = [tuple(p) for p in config["outline"]]
    draw.line(points + points[:1], fill="lime", width=2)
    for name, point in config["landmarks"].items():
        x,y = point
        draw.ellipse((x-2,y-2,x+2,y+2),fill="yellow",outline="black")
        draw.text((x+3 if x<image.width/2 else x-3,y), name, fill="white",
                  anchor="lm" if x<image.width/2 else "rm", stroke_width=1,stroke_fill="black")
    for name, rect in {"fur":config["fur_patch"], **config.get("paw_patches",{})}.items():
        draw.rectangle(rect,outline="cyan",width=2)
        draw.text(rect[:2], name, fill="cyan",stroke_width=1,stroke_fill="black")
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--coat-texture", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Save registration and landmark overlay before rendering")
    args = parser.parse_args()
    photo, annotation = args.photo.resolve(), args.annotation.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Output directory already exists. Choose a new result directory.")
    config = registration_for(photo, annotation)
    saved_coat = config.pop("coat_texture", None)
    coat = args.coat_texture or (annotation.parent / saved_coat if saved_coat else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cat-render-", dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        if coat:
            coat = coat.resolve()
            with Image.open(coat) as image:
                image.verify()
            destination = stage / ("coat" + coat.suffix.lower())
            shutil.copyfile(coat, destination)
            config["coat_texture"] = destination.name
        registration = stage / "registration.json"
        registration.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        overlay(photo, config, stage / "landmarks.png")
        if args.check_only:
            stage.rename(output)
            return
        shutil.copyfile(ROOT / "assets/cat_base.pdf", stage / "cat_base.pdf")
        generate(photo, registration, stage / "cat", ROOT / "assets/cat_base",
                 ROOT / "assets/viewer.html")
        stage.rename(output)
    print(f"Created {output}")


if __name__ == "__main__":
    main()
