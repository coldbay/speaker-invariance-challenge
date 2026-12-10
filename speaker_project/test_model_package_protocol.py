import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from model_package_protocol import (VERSION,sha,save,parse,pack_package,unpack_package,validate_package,validate_job_result)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.folder=self.root/'pkg';self.folder.mkdir()
        (self.folder/'predict.py').write_text('raise SystemExit(0)')
        self.manifest={'protocol':VERSION,'system_id':'test','title':'Test','entrypoint':'predict.py',
            'runtime_profile':'python312-stdlib','model_revision':None,'files':{'predict.py':sha(self.folder/'predict.py')}}
        save(self.folder/'package.json',self.manifest)
        self.request={'clip_id':'clip','conversation_offset_seconds':27.2,'targets':[{'segment_id':'t'}],
            'registered_speakers':['A','B'],'input_seconds':87.2}
        self.result={'clip_id':'clip','conversation_offset_seconds':27.2,'predictions':[{'segment_id':'t','speaker':None}],'segments':None}
    def tearDown(self):self.temp.cleanup()
    def test_round_trip(self):
        archive=self.root/'p.zip';pack_package(self.folder,archive)
        self.assertEqual(unpack_package(archive,self.root/'out'),self.manifest)
    def test_changed_code_rejected(self):
        (self.folder/'predict.py').write_text('changed')
        with self.assertRaises(ValueError):validate_package(self.folder)
    def test_self_authorized_role_rejected(self):
        save(self.folder/'package.json',{**self.manifest,'operator_role':'integrated'})
        with self.assertRaises(ValueError):validate_package(self.folder)
    def test_unapproved_runtime_rejected(self):
        save(self.folder/'package.json',{**self.manifest,'runtime_profile':'arbitrary-pip-install'})
        with self.assertRaises(ValueError):validate_package(self.folder)
    def test_unlisted_file_rejected(self):
        (self.folder/'answer.json').write_text('{}')
        with self.assertRaises(ValueError):validate_package(self.folder)
    def test_zip_escape_case_alias_and_symlink(self):
        for names in [('..\\escape',),('../escape',),('/escape',),('C:/escape',),('a.py','A.py'),('con.txt',)]:
            with self.subTest(names=names):
                archive=self.root/'bad.zip'
                with zipfile.ZipFile(archive,'w') as z:
                    for n in names:z.writestr(n,'bad')
                with self.assertRaises(ValueError):unpack_package(archive,self.root/'bad')
                self.assertFalse((self.root/'bad').exists())
        archive=self.root/'bad.zip'
        with zipfile.ZipFile(archive,'w') as z:
            entry=zipfile.ZipInfo('link');entry.create_system=3;entry.external_attr=0o120777<<16;z.writestr(entry,'/outside')
        with self.assertRaises(ValueError):unpack_package(archive,self.root/'bad')
    def test_duplicate_and_nan(self):
        for text in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError):parse(text)
    def test_null_and_empty_asr_are_distinct(self):
        self.assertIsNone(validate_job_result(self.result,self.request)['segments'])
        r=copy.deepcopy(self.result);r['segments']=[]
        self.assertEqual(validate_job_result(r,self.request)['segments'],[])
    def test_invalid_predictions_rejected(self):
        for predictions in ([],[{'segment_id':'t','speaker':'Z'}],[{'segment_id':'t','speaker':None}]*2):
            with self.subTest(predictions=predictions):
                with self.assertRaises(ValueError):validate_job_result({**self.result,'predictions':predictions},self.request)
    def test_time_text_bounds(self):
        for left,right in ((-1,1),(1,90),(1,float('inf')),(1,1),(True,2)):
            r=copy.deepcopy(self.result);r['segments']=[{'start':left,'end':right,'speaker':'S1','text':'hello'}]
            with self.assertRaises(ValueError):validate_job_result(r,self.request)
    def test_wrong_job_and_offset(self):
        for field,value in (('clip_id','different'),('conversation_offset_seconds',0),('conversation_offset_seconds',True)):
            with self.assertRaises(ValueError):validate_job_result({**self.result,field:value},self.request)


if __name__=='__main__':unittest.main()
