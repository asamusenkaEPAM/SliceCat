"""Build or verify the current, self-contained SliceCat.skill archive."""

import argparse
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'skills/slicecat'
DEFAULT_OUTPUT = ROOT / 'output/SliceCat.skill'
MANIFEST = (
    'SKILL.md', 'agents/openai.yaml', 'requirements.txt',
    'assets/cat_base.json', 'assets/cat_base.obj', 'assets/cat_base.pdf',
    'assets/painted-template/cat.html', 'assets/painted-template/cat.json',
    'assets/painted-template/cat.obj', 'assets/painted-template/metadata.json',
    'assets/viewer.html', 'references/net-painting.md', 'references/photo-workflow.md',
    'scripts/box_cat.py', 'scripts/color_reference.py', 'scripts/joint_blend.py',
    'scripts/joint_check.py', 'scripts/painted_net.py',
    'scripts/photo_texture.py', 'scripts/reference_cat.py', 'scripts/run.py',
    'scripts/portrait.py', 'scripts/texture_view.js', 'scripts/nets.js', 'scripts/viewer.js',
)
TEXT_SUFFIXES = {'.md', '.yaml', '.txt', '.json', '.obj', '.html', '.py', '.js'}


def source_files():
    files = [SOURCE / relative for relative in sorted(MANIFEST)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError(f'File outside skill directory: {path}')
    return files


def payload(path):
    data = path.read_bytes()
    return data.replace(b'\r\n', b'\n') if path.suffix in TEXT_SUFFIXES else data


def verify(output):
    expected = {f'{SOURCE.name}/{p.relative_to(SOURCE).as_posix()}': p
                for p in source_files()}
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed.')
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError('Archive contents are stale. Rebuild the skill.')
        for name, path in expected.items():
            if archive.read(name) != payload(path):
                raise ValueError(f'Archive is stale: {name}. Rebuild the skill.')
    return output


def package(output):
    output = output.resolve()
    if output.is_relative_to(SOURCE.resolve()):
        raise ValueError('Place the archive outside the skill source folder.')
    files = source_files()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the previous golden archive until its replacement is verified.
    descriptor, temporary = tempfile.mkstemp(dir=output.parent, suffix='.tmp')
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
            for path in files:
                # Fixed timestamp and permissions, independent of the checkout.
                info = ZipInfo(f'{SOURCE.name}/{path.relative_to(SOURCE).as_posix()}')
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payload(path), compress_type=ZIP_DEFLATED)
        verify(temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--check', action='store_true',
                        help='Fail if the archive differs from current skill source.')
    args = parser.parse_args()
    print(verify(args.output) if args.check else package(args.output))
