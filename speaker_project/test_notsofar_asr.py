import unittest

from notsofar_asr_metrics import eligibility, word_error_rates, hypothesis_words
from notsofar_asr_reference import point_allowed


def segment(words, speaker='A', start=0, end=1):
    return {'session_id': 'x', 'speaker': speaker, 'words': words, 'start_time': start, 'end_time': end}


class NotsofarAsrTests(unittest.TestCase):
    def test_gate_direction_equality_and_missing_configuration(self):
        self.assertTrue(eligibility(.2, .2)['eligible'])
        self.assertFalse(eligibility(.21, .2)['eligible'])
        self.assertFalse(eligibility(float('nan'), .2)['eligible'])
        self.assertIsNone(eligibility(.1, None)['eligible'])

    def test_perfect_deletion_and_substitution(self):
        ref = [segment('hello world')]
        perfect = [segment('hello', start=.2, end=.2), segment('world', start=.8, end=.8)]
        self.assertEqual(word_error_rates(ref, perfect)['tcorcwer']['error_rate'], 0)
        self.assertEqual(word_error_rates(ref, [])['tcorcwer']['deletions'], 2)
        changed = [segment('hello', start=.2, end=.2), segment('wrong', start=.8, end=.8)]
        self.assertEqual(word_error_rates(ref, changed)['tcorcwer']['substitutions'], 1)

    def test_overlap_and_anonymous_identity_permutation(self):
        ref = [segment('hello', 'A'), segment('world', 'B')]
        hyp = [segment('hello', 'other2', .5, .5), segment('world', 'other1', .5, .5)]
        rates = word_error_rates(ref, hyp)
        self.assertEqual(rates['tcorcwer']['errors'], 0)
        self.assertEqual(rates['tcpwer']['errors'], 0)

    def test_enrollment_and_unknown_region_are_not_asr_insertions(self):
        raw = [{'start': 0., 'end': 1., 'speaker': 'X', 'text': 'reference'},
               {'start': 10., 'end': 12., 'speaker': 'X', 'text': 'hello world'}]
        info = {'seconds': 2., 'ignored_intervals': [(1., 2.)]}
        hyp = hypothesis_words(raw, 'x', 10., info, lambda x: x)
        self.assertEqual([w['words'] for w in hyp], ['hello'])
        self.assertFalse(point_allowed(.5, 2, [(0, 1)]))


if __name__ == '__main__': unittest.main()
