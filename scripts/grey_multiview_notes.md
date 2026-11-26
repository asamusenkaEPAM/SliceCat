# Grey cat multiview prototype

The approved artwork is `output/grey-views/character-sheet.png` (1536 × 1024).
Its five views are registered manually in `apply_grey_views.py`; this registration
is specific to this cat and is not an automatic arbitrary-sheet workflow.

Run from the repository root with the project dependencies installed:

```sh
python scripts/apply_grey_views.py --output output/grey-multiview
```

The generator uses the compact nine-part geometry from `grey_prototype.py`.
It blends front, profile, rear and crown projections in component coordinates.
Missing coverage uses a coat texture with a matching mean colour. The unobstructed
half of the rear reference supplies both halves to avoid baking its raised tail
onto the head and body. This symmetry is appropriate for the grey prototype,
but must not be assumed for an asymmetrically marked pet.

The same baked face images drive the printable PDF, assembled PNG and standalone
HTML viewer. Output also includes the numbered white assembly guide, OBJ and
JSON face mappings. Print at 100% scale and check the 20 mm ruler.

Known limits: the drawing has rounded anatomy, while the physical template has
flat cheeks, wedge feet and a straight tail. Some transitions still differ in
fur scale and direction. The compact geometry needs a new physical assembly
check. Generated views infer markings absent from the input photo.

Verification: nine watertight solids, planar faces, preserved net edge lengths,
paired seams, no face/tab intersections, A4 margins and existing viewer silhouette
regression test. PDFs and interactive views require visual review after changes.
Keep this prototype separate from the distributed skill until its appearance
and physical assembly have been approved.
