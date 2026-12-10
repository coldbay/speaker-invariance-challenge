import unittest

from run_notsofar_public_moss import validate_public_rows
from evaluate_submission import score, CONDITIONS


class ModelProtocolTests(unittest.TestCase):
    def test_private_duplicate_or_labeled_inputs_are_rejected(self):
        row = {'clip_id': 'x', 'split': 'public_candidate', 'segments': [{'segment_id': 'a', 'start': 0, 'end': .5}]}
        validate_public_rows([row])
        with self.assertRaises(ValueError): validate_public_rows([{**row, 'split': 'private_candidate'}])
        with self.assertRaises(ValueError): validate_public_rows([row, row])
        with self.assertRaises(ValueError): validate_public_rows([{**row, 'segments': [{**row['segments'][0], 'speaker': 'A'}]}])

    def test_full_condition_scoring_includes_short_hard_and_counts_flip_once(self):
        utterances = [dict(segment_id='main', start=0., end=1., truncated=False, score_eligible=True,
                          other_speaker_word_overlap_fraction=0., speaker='A', position='context', duration=1.),
                      dict(segment_id='short', start=2., end=2.5, truncated=False, score_eligible=False,
                          other_speaker_word_overlap_fraction=0., speaker='B', position='context', duration=.5)]
        truth = [dict(clip_id='x', split='public_candidate', meeting='synthetic', event='test',
                      review_status='synthetic_test_only', utterances=utterances, same_speaker_pairs=[])]
        table = {(c, 'x'): {'main': 'A', 'short': 'B'} for c in CONDITIONS}
        report = score(table, truth)
        self.assertEqual(report['hard']['all']['invariant_correct'], 1)
        table[(CONDITIONS[-1], 'x')]['short'] = 'A'
        report = score(table, truth)
        self.assertEqual(report['main']['invariant_correct'], 1)
        self.assertEqual(report['hard']['all']['invariant_correct'], 0)
        self.assertEqual(report['hard']['all']['flipped'], 1)


if __name__ == '__main__': unittest.main()
