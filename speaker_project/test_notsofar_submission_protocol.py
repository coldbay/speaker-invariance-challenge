import copy
import json
from pathlib import Path
import tempfile
import unittest

from evaluate_submission import CONDITIONS
from evaluation_io import sha
from notsofar_submission_protocol import parse_json, validate_submission, write_submission
from evaluate_notsofar_submission import preview_ranking
from build_notsofar_evaluation_preview import make_context


class SubmissionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)/'submission'
        self.contract={'input_sha256':'a'*64,'conditions_sha256_lf':'b'*64,
            'clips':{'clip':{'speakers':['A','B'],'target_ids':['first','second'],'seconds':2.}},
            'jobs':{c:{'clip':{'offset':2.,'seconds':4.}} for c in CONDITIONS}}
        self.records={(c,'clip'):{'clip_id':'clip','conversation_offset_seconds':2.,
            'predictions':[{'segment_id':'first','speaker':'A'},{'segment_id':'second','speaker':None}],
            'segments':[{'start':2.,'end':3.,'speaker':'anonymous','text':'hello'}]} for c in CONDITIONS}
        write_submission(self.folder,self.contract,'synthetic','Synthetic result',self.records)

    def rewrite_rows(self,mutate):
        path=self.folder/(CONDITIONS[0]+'.jsonl');rows=[json.loads(s) for s in path.read_text().splitlines()]
        mutate(rows);path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        self.refresh_hash(path)

    def refresh_hash(self,path):
        mpath=self.folder/'submission.json';manifest=json.loads(mpath.read_text())
        manifest['files'][path.name]=sha(path);mpath.write_text(json.dumps(manifest),encoding='utf-8')

    def test_valid_null_prediction_is_kept_and_no_gold_is_required(self):
        report=validate_submission(self.folder,self.contract)
        self.assertEqual(report['target_predictions'],20)
        self.assertEqual(report['missing_asr_jobs'],0)
        self.assertIsNone(report['records'][(CONDITIONS[0],'clip')]['predictions'][1]['speaker'])

    def test_missing_condition_is_not_silently_scored_as_missing_predictions(self):
        (self.folder/(CONDITIONS[0]+'.jsonl')).unlink()
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_missing_or_duplicate_clip_is_rejected(self):
        self.rewrite_rows(lambda rows:rows.append(copy.deepcopy(rows[0])))
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_missing_target_is_rejected(self):
        self.rewrite_rows(lambda rows:rows[0]['predictions'].pop())
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_duplicate_target_is_rejected_instead_of_dictionary_overwrite(self):
        self.rewrite_rows(lambda rows:rows[0]['predictions'].__setitem__(1,copy.deepcopy(rows[0]['predictions'][0])))
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_unknown_registered_speaker_is_rejected(self):
        self.rewrite_rows(lambda rows:rows[0]['predictions'][0].__setitem__('speaker','S99'))
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_wrong_time_offset_is_rejected(self):
        self.rewrite_rows(lambda rows:rows[0].__setitem__('conversation_offset_seconds',0.))
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_segment_outside_actual_input_is_rejected(self):
        self.rewrite_rows(lambda rows:rows[0]['segments'][0].__setitem__('end',5.))
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_absent_transcript_and_explicit_empty_transcript_remain_distinct(self):
        self.rewrite_rows(lambda rows:rows[0].__setitem__('segments',None))
        self.assertEqual(validate_submission(self.folder,self.contract)['missing_asr_jobs'],1)
        self.rewrite_rows(lambda rows:rows[0].__setitem__('segments',[]))
        self.assertEqual(validate_submission(self.folder,self.contract)['missing_asr_jobs'],0)

    def test_file_tampering_is_rejected_before_scoring(self):
        path=self.folder/(CONDITIONS[0]+'.jsonl');path.write_text(path.read_text().replace('hello','changed'),encoding='utf-8')
        with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_participant_cannot_assign_operator_role_or_change_input_version(self):
        path=self.folder/'submission.json';original=json.loads(path.read_text())
        for field,value in [('operator_role','integrated'),('input_sha256','wrong')]:
            path.write_text(json.dumps({**original,field:value}),encoding='utf-8')
            with self.assertRaises(ValueError):validate_submission(self.folder,self.contract)

    def test_nonfinite_values_and_duplicate_json_keys_are_rejected(self):
        for text in ('{"x":NaN}','{"x":Infinity}','{"x":1,"x":2}'):
            with self.assertRaises(ValueError):parse_json(text)

    def test_private_cohort_cannot_be_enabled_by_pointing_at_another_folder(self):
        root=Path(self.temp.name)/'private_attempt';data=root/'prepared/public_candidate';data.mkdir(parents=True)
        (data/'inputs.jsonl').write_text('{"split":"private_candidate"}\n',encoding='utf-8')
        output=root/'context.json'
        with self.assertRaisesRegex(ValueError,'Public candidate preview only'):
            make_context(root,root/'unused_run',output)
        self.assertFalse(output.exists())


class PreviewRankingTests(unittest.TestCase):
    def row(self,system,correct,role='integrated',eligible=True,status='draft_eligible',version='same'):
        return {'system_id':system,'evaluation_id':version,'preview_rank_eligible':eligible,'operator_role':role,
                'rank_status':status,'attribution':{'hard':{'all':{'invariant_correct':correct,'utterances':10}}}}

    def test_ties_share_rank_and_no_unapproved_secondary_metric_breaks_tie(self):
        rows=[self.row('z',3),self.row('a',3),self.row('b',1)]
        self.assertEqual([(r['system_id'],r['rank']) for r in preview_ranking(rows)],[('a',1),('z',1),('b',3)])

    def test_reference_ablation_and_pending_policy_are_not_ranked(self):
        rows=[self.row('reference',10,'speaker_reference'),self.row('ablation',9,'ablation'),
              self.row('unreviewed',8,'unreviewed'),self.row('pending',7,status='asr_policy_pending')]
        self.assertEqual(preview_ranking(rows),[])

    def test_different_evaluation_versions_or_duplicate_systems_are_rejected(self):
        for rows in ([self.row('a',1),self.row('b',2,version='different')],[self.row('a',1),self.row('a',1)]):
            with self.assertRaises(ValueError):preview_ranking(rows)


if __name__=='__main__':unittest.main()
