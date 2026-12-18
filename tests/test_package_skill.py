"""Check delivery freshness and preservation of the previous archive."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/package_skill.py'
SPEC = importlib.util.spec_from_file_location('package_skill', SCRIPT)
packager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packager)


class PackageSkillTest(unittest.TestCase):
    def test_manifest_and_reproducible_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'slicecat'
            source.mkdir()
            (source / '.env.test').write_bytes(b'local only')
            (source / 'sample.pdf').write_bytes(b'binary\r\n')
            document = source / 'SKILL.md'
            document.write_bytes(b'one\r\ntwo\r\n')
            with patch.object(packager, 'SOURCE', source), \
                    patch.object(packager, 'MANIFEST', ('SKILL.md', 'sample.pdf')):
                archive = packager.package(Path(directory) / 'SliceCat.skill')
                original = archive.read_bytes()
                with ZipFile(archive) as files:
                    self.assertEqual(files.namelist(), ['slicecat/SKILL.md', 'slicecat/sample.pdf'])
                    self.assertEqual(files.read('slicecat/sample.pdf'), b'binary\r\n')
                document.write_bytes(b'one\ntwo\n')
                packager.verify(archive)
                self.assertEqual(packager.package(archive).read_bytes(), original)
                document.unlink()
                with self.assertRaises(FileNotFoundError):
                    packager.package(archive)
                self.assertEqual(archive.read_bytes(), original)

    def test_changed_source_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'slicecat'
            source.mkdir()
            document = source / 'SKILL.md'
            document.write_text('original', encoding='utf-8')
            with patch.object(packager, 'SOURCE', source), \
                    patch.object(packager, 'source_files', return_value=[document]):
                archive = packager.package(Path(directory) / 'SliceCat.skill')
                packager.verify(archive)
                document.write_text('updated', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'stale'):
                    packager.verify(archive)
                packager.package(archive)
                packager.verify(archive)

    def test_failed_replacement_preserves_previous_delivery(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'SliceCat.skill'
            archive.write_bytes(b'previous delivery')
            with patch.object(packager, 'verify', side_effect=ValueError('failed')):
                with self.assertRaisesRegex(ValueError, 'failed'):
                    packager.package(archive)
            self.assertEqual(archive.read_bytes(), b'previous delivery')
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])


if __name__ == '__main__':
    unittest.main()
