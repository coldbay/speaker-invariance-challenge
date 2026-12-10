import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from checkpoint_model_package_run import restore
from model_package_protocol import digest


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.plan={'jobs':[]};self.files={'plan.json':json.dumps(self.plan).encode(),'completion.json':b'{}'}
    def tearDown(self):self.temp.cleanup()
    def archive(self,changed=False,extra=None):
        m={'version':'notsofar-model-run-checkpoint-v1','audio_included':False,'weights_included':False,'runtime_included':False,
           'plan_sha256':digest(self.plan),'files':{n:hashlib.sha256(b).hexdigest() for n,b in self.files.items()},
           'original_package_sha256':hashlib.sha256(b'package').hexdigest(),'completed_jobs':0}
        p=self.root/'checkpoint.zip'
        with zipfile.ZipFile(p,'w') as z:
            z.writestr('checkpoint_manifest.json',json.dumps(m));z.writestr('model_package.zip',b'package')
            for n,b in self.files.items():z.writestr('run/'+n,b'changed' if changed else b)
            if extra:z.writestr(extra,b'bad')
        return p
    def test_roundtrip(self):
        result=restore(self.archive(),self.root/'restored')
        self.assertEqual(result['completed_jobs'],0)
        self.assertEqual((self.root/'restored/run/plan.json').read_bytes(),self.files['plan.json'])
    def test_changed_files_rejected(self):
        with self.assertRaises(ValueError):restore(self.archive(changed=True),self.root/'out')
        self.assertFalse((self.root/'out').exists())
    def test_escape_and_extra_files_rejected(self):
        for name in ('../escape','run/audio.wav','unlisted.txt'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):restore(self.archive(extra=name),self.root/'out')
    def test_existing_destination_preserved(self):
        out=self.root/'out';out.mkdir();(out/'marker').write_text('preserve')
        with self.assertRaises(FileExistsError):restore(self.archive(),out)
        self.assertEqual((out/'marker').read_text(),'preserve')


if __name__=='__main__':unittest.main()
