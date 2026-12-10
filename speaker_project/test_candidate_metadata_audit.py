"""Guard the audit against inflated overlap, identity, and enrollment counts."""
from collections import Counter
import unittest

from audit_candidate_metadata import (
    IntervalUnion, Meeting, Utterance, audit_meeting, classify,
    connected_components, parse_rows, reference_pair, reserved_meeting_plan, seconds,
)


def meeting(name, speakers, rows=None, dataset='example'):
    return Meeting(dataset, name, ['audit'], 180, rows or [], speakers, {})


class CandidateAuditTests(unittest.TestCase):
    def test_overlap_is_time_union_not_sum_or_word_count(self):
        index = IntervalUnion([(0, 3), (1, 4), (2, 4), (6, 7)])
        self.assertEqual(index.coverage(0, 10), 5)
        self.assertEqual(index.coverage(2, 6.5), 2.5)
        self.assertEqual(list(index.gaps(1, 8)), [(4, 6), (7, 8)])
        self.assertEqual(index.coverage(4, 6), 0)

    def test_source_clocks_and_invalid_values(self):
        self.assertAlmostEqual(seconds('01:02:03.25'), 3723.25)
        for bad in ['NaN', 'Infinity']:
            with self.assertRaises(ValueError):
                seconds(bad)

    def test_existing_tier_boundaries(self):
        self.assertEqual(classify(.299, 0), 'outside_duration_range')
        self.assertEqual(classify(.3, 0), 'short_clean')
        self.assertEqual(classify(.799, .051), 'short_overlap')
        self.assertEqual(classify(.8, .05), 'main_like')
        self.assertEqual(classify(15, .3), 'overlap_light')
        self.assertEqual(classify(15, .301), 'overlap_heavy')
        self.assertEqual(classify(15.001, 1), 'outside_duration_range')

    def test_cross_meeting_speaker_links_are_transitive_and_namespaced(self):
        meetings = [meeting('a', ['p', 'q']), meeting('b', ['q', 'r']),
                    meeting('c', ['r', 's']), meeting('d', ['p'], dataset='another')]
        groups = connected_components(meetings)
        self.assertEqual([len(group) for group in groups], [3, 1])

    def test_two_reference_windows_must_use_distinct_utterances(self):
        self.assertEqual(reference_pair([(0, 3, 0), (10, 13, 0)]), [])
        pair = reference_pair([(0, 3, 0), (10, 13, 0), (2, 5, 1)])
        self.assertEqual(pair, [(2, 5, 1), (10, 13, 0)])

    def test_enrollment_is_outside_the_entire_input_window(self):
        candidates = [(0, 3, 0), (10, 13, 1), (20, 23, 2)]
        self.assertEqual(reference_pair(candidates, (0, 21)), [])
        pair = reference_pair(candidates, (3, 10))
        self.assertEqual(pair, [(0, 3, 0), (10, 13, 1)])

    def test_word_time_failure_cannot_appear_as_clean_hard(self):
        rows = [Utterance(0, .5, 'A', 'yes', [(0, .5)], True),
                Utterance(0, 1, 'B', 'unknown words', [], False)]
        audit = audit_meeting(meeting('x', ['A', 'B'], rows))
        self.assertEqual(audit['word_timed_native_candidates']['hard_all'], 0)
        self.assertEqual(audit['word_timed_native_candidates']['unresolved_word_timing'], 2)
        self.assertEqual(audit['segment_overlap_proxy']['short_overlap'], 1)

    def test_duplicate_source_rows_do_not_inflate_utterances(self):
        row = {'start_time': 0, 'end_time': 1, 'speaker_id': 'A',
               'text': 'hello', 'word_timing': [['hello', 0, 1]]}
        quality = Counter()
        parsed = parse_rows([row, dict(row)], 'notsofar', quality)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(quality['duplicate_rows_removed'], 1)

    def test_invalid_word_time_is_not_partially_retained(self):
        row = {'start_time': 0, 'end_time': 1, 'speaker_id': 'A',
               'text': 'hello again', 'word_timing': [['hello', 0, .5], ['again', .7, .6]]}
        parsed = parse_rows([row], 'notsofar', Counter())
        self.assertFalse(parsed[0].timed)
        self.assertEqual(parsed[0].words, [])

    def test_zero_duration_aligned_word_has_zero_time_coverage(self):
        row = {'start_time': 0, 'end_time': 1, 'speaker_id': 'A',
               'text': 'hello again', 'word_timing': [['hello', 0, 1], ['again', 1, 1]]}
        quality = Counter()
        parsed = parse_rows([row], 'notsofar', quality)
        self.assertTrue(parsed[0].timed)
        self.assertEqual(parsed[0].words, [(0, 1)])
        self.assertEqual(quality['zero_duration_alignment_words'], 1)

    def test_reserved_enrollment_meeting_is_never_scored_in_the_proposal(self):
        rows = [Utterance(0, 4, 'A', 'one'), Utterance(5, 9, 'A', 'two'),
                Utterance(10, 14, 'B', 'three'), Utterance(15, 19, 'B', 'four')]
        meetings = [meeting('a', ['A', 'B'], rows), meeting('b', ['A', 'B'], rows)]
        audits = [audit_meeting(m) for m in meetings]
        summary, private = reserved_meeting_plan(meetings, audits)
        self.assertEqual(summary['reserved_meetings'], 1)
        self.assertEqual(summary['retained_meetings'], 1)
        self.assertFalse(set(private['reserved_meeting_ids']) & set(private['retained_meeting_ids']))


if __name__ == '__main__':
    unittest.main()
