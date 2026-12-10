import io
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile
import hashlib

from import_notsofar_results import safe_members, condition_hash_status


class ResultImportTests(unittest.TestCase):
    def test_path_escape_and_windows_names_rejected(self):
        for name in ['../outside.json', '/absolute.json', 'C:/outside.json', '..\\outside.json']:
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, 'w') as archive: archive.writestr(name, '{}')
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive, self.assertRaises(ValueError): safe_members(archive)

    def test_duplicate_names_rejected(self):
        stream = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with zipfile.ZipFile(stream, 'w') as archive:
                archive.writestr('plan.json', '{}'); archive.writestr('plan.json', '{}')
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive, self.assertRaises(ValueError): safe_members(archive)

    def test_only_line_ending_difference_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'conditions.jsonl'; path.write_bytes(b'{"clip_id":"x"}\r\n')
            expected = hashlib.sha256(b'{"clip_id":"x"}\n').hexdigest()
            self.assertEqual(condition_hash_status(path, expected), 'only_crlf_to_lf')
            path.write_bytes(b'{"clip_id":"changed"}\r\n')
            with self.assertRaises(ValueError): condition_hash_status(path, expected)

    def test_symlink_member_rejected(self):
        stream = io.BytesIO(); item = zipfile.ZipInfo('jobs/link.json')
        item.create_system = 3; item.external_attr = 0o120777 << 16
        with zipfile.ZipFile(stream, 'w') as archive: archive.writestr(item, '../other')
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive, self.assertRaises(ValueError): safe_members(archive)

    def test_larger_cohort_limit_is_explicit_not_implicitly_unbounded(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for index in range(101): archive.writestr(f'jobs/{index}.json', '{}')
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            with self.assertRaises(ValueError): safe_members(archive)
            self.assertEqual(len(safe_members(archive, max_members=101)), 101)


if __name__ == '__main__': unittest.main()
