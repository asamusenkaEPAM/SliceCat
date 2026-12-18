# Repository Guidelines

## Project Structure & Module Organization

This Python project generates printable cat papercraft locally. The reference model has passed a user assembly check. The portable photo-to-papercraft workflow is in `skills/slicecat/`.

- `scripts/reference_cat.py` builds the nine-component base model and exports PDF, PNG, OBJ with UV coordinates, and JSON face mappings.
- `scripts/2_unfold_to_pdf.py` unfolds closed triangular meshes, adds glue tabs, and packs A4 pages.
- `scripts/cat_template.py` and `scripts/photo_texture.py` provide geometry and photo registration. `box_cat.py` and `kitten.py` generate alternative designs.
- Top-level `assets/`, `examples/` and `output/` hold local experiment inputs and results and are ignored by Git, except the tracked delivery `output/SliceCat.skill`. Portable template assets live inside the skill.
- `SKILL.md` routes to the portable workflow. `tests/` contains unittest checks for atlas registration, geometry, face protection and the viewer rasterizer.
- `skills/slicecat/` is the distributable skill, including its runtime scripts, template assets, and photo annotation instructions.

## Build, Test, and Development Commands

Run commands from the repository root in an activated Python virtual environment.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python scripts/reference_cat.py --output output/cat_base
python scripts/2_unfold_to_pdf.py model.obj -o output/model.pdf
python -m compileall -q scripts
python -m unittest discover -s tests -v
python scripts/package_skill.py
```

The generators produce printable artifacts directly. `compileall` checks Python syntax; `package_skill.py` builds the portable archive. Use each script’s `--help` for photo and preview options.

## Golden Skill Delivery

The skill name is `slicecat`, displayed as **SliceCat**. Keep source in `skills/slicecat/`.
After every implementation iteration, run the relevant checks, then run
`python scripts/package_skill.py` and `python scripts/package_skill.py --check`
before reporting completion. The single current delivery is `output/SliceCat.skill`;
overwrite it instead of creating dated or numbered alternatives. Include the
rebuilt archive in the same commit as skill changes. The archive is tracked in
Git and must ship with the repository. Link it
in the final response when the iteration changes the skill. Do not declare a
delivery current if verification fails. Packaging preserves the previous archive
until the replacement passes integrity and source-content checks.

## Coding Style & Naming Conventions

Use four-space indentation, readable `snake_case` names, and `PascalCase` classes. Keep dimensions in millimetres and preserve vertex correspondence between 3D faces, UVs, and paper coordinates. Prefer NumPy operations for geometry and `pathlib.Path` for files. Keep existing command-line options compatible. No formatter or linter is configured.

## Testing Guidelines

Use unittest with `tests/test_<module>.py`; no coverage target is configured. Node.js is required for the viewer rasterizer test. For geometry changes, verify closed solids, planar faces, preserved edge lengths, paired seam numbers, nonoverlapping faces and tabs, and page margins. Render every affected PDF page and inspect the assembled preview. Distinguish digital verification from physical assembly.

For in-app browser checks, serve HTML through a temporary HTTP server bound to `127.0.0.1`. Open the loopback URL, record verification, and stop the server afterward. Handle this autonomously because `file://` navigation is blocked there. The embedded viewer contains a model snapshot and needs refreshing when geometry changes.

## Commit & Pull Request Guidelines

Use concise imperative commit messages such as `Add planar ear geometry`. Keep changes focused. PRs should describe the requested outcome, affected generators, verification commands, and remaining limitations. Include updated previews for geometry changes and link an issue when applicable. Keep temporary checks under ignored `tmp/`; raw photos and generated cat outputs are local. Commit the golden `output/SliceCat.skill` delivery. Include only reusable skill assets in its archive.
