"""Build or verify the current, self-contained SliceCat.skill archive."""

import argparse
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'skills/slicecat'
DEFAULT_OUTPUT = ROOT / 'output/SliceCat.skill'


def source_files():
    required = ['SKILL.md', 'agents/openai.yaml', 'requirements.txt',
                'scripts/painted_net.py', 'references/net-painting.md',
                'assets/painted-template/cat.html',
                'assets/painted-template/cat.obj',
                'assets/painted-template/cat.json']
    for relative in required:
        if not (SOURCE / relative).is_file():
            raise FileNotFoundError(SOURCE / relative)
    return [path for path in sorted(SOURCE.rglob('*'))
            if path.is_file() and '__pycache__' not in path.parts
            and path.suffix not in ('.pyc', '.pyo')
            and path.name not in ('.DS_Store', 'Thumbs.db')]


def verify(output):
    expected = {f'{SOURCE.name}/{p.relative_to(SOURCE).as_posix()}': p
                for p in source_files()}
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed.')
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError('Archive contents are stale. Rebuild the skill.')
        for name, path in expected.items():
            if archive.read(name) != path.read_bytes():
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
                archive.write(path, Path(SOURCE.name) / path.relative_to(SOURCE))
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
