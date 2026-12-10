"""Linux tests: real symlink semantics and operator approval inventory."""
from pathlib import Path
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform=='linux','Linux runtime inventory semantics')
class InventoryTests(unittest.TestCase):
    def setUp(self):
        from record_model_runtime import record
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name);self.root=self.base/'runtime';self.root.mkdir()
        (self.root/'lib').mkdir();(self.root/'lib/code.py').write_text('approved')
        self.receipt=self.base/'inventory.json';record(self.root,self.receipt)
    def tearDown(self):self.temp.cleanup()
    def check(self):
        from run_model_package import verify_inventory
        return verify_inventory(self.root,self.receipt)
    def test_approved_tree(self):self.assertEqual(len(self.check()),64)
    def test_changed_file(self):
        (self.root/'lib/code.py').write_text('changed')
        with self.assertRaises(ValueError):self.check()
    def test_extra_file(self):
        (self.root/'extra').write_text('new')
        with self.assertRaises(ValueError):self.check()
    def test_internal_directory_symlink(self):
        from record_model_runtime import record
        (self.root/'lib64').symlink_to('lib',target_is_directory=True);record(self.root,self.receipt)
        self.assertEqual(len(self.check()),64)
        (self.root/'other').mkdir();(self.root/'lib64').unlink();(self.root/'lib64').symlink_to('other',target_is_directory=True)
        with self.assertRaises(ValueError):self.check()
    def test_external_symlink(self):
        from record_model_runtime import record
        (self.root/'outside').symlink_to('/usr/bin/python3')
        with self.assertRaises(ValueError):record(self.root,self.receipt)
    def test_inventory_cannot_write_into_runtime(self):
        from record_model_runtime import record
        with self.assertRaises(ValueError):record(self.root,self.root/'inventory.json')


if __name__=='__main__':unittest.main()
