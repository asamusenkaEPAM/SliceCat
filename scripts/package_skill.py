"""Create a shareable archive containing only the self-contained skill."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'skills/pure-python-papercraft'


def package(output):
    output = output.resolve()
    if output.is_relative_to(SOURCE.resolve()):
        raise ValueError('Place the archive outside the skill source folder.')
    required = ['SKILL.md', 'scripts/painted_net.py', 'references/net-painting.md',
                'assets/painted-template/cat.html', 'assets/painted-template/cat.obj']
    for relative in required:
        if not (SOURCE / relative).is_file():
            raise FileNotFoundError(SOURCE / relative)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(SOURCE.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            if path.suffix in ('.pyc', '.pyo') or path.name in ('.DS_Store', 'Thumbs.db'):
                continue
            archive.write(path, Path(SOURCE.name) / path.relative_to(SOURCE))
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'output/pure-python-papercraft-net-painting.zip')
    print(package(parser.parse_args().output))
