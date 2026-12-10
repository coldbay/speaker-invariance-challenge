import unittest

from audit_notsofar_failures import coverage_audit, contiguous_tokens, union_length


def segment(start, end, speaker):
    return {'start': start, 'end': end, 'speaker': speaker}


class CoverageAuditTests(unittest.TestCase):
    def test_unmapped_emission_is_distinct_from_absent_emission(self):
        target = {'start': 0., 'end': 1.}
        result = coverage_audit([segment(10, 11, 'new')], {'old': 'A'}, target, 10)
        self.assertEqual(result['missing_category'], 'only_unmapped_anonymous_coverage')
        result = coverage_audit([segment(9, 9.5, 'old')], {'old': 'A'}, target, 10)
        self.assertEqual(result['missing_category'], 'no_emitted_segment_at_target_time')
        self.assertEqual(result['nearest_emitted_interval_gap_seconds'], .5)

    def test_equal_registered_overlap_is_a_tie_even_with_other_unmapped_speech(self):
        result = coverage_audit([segment(0, 1, 'x'), segment(0, 1, 'y'), segment(0, 1, 'z')],
                                {'x': 'A', 'y': 'B'}, {'start': 0, 'end': 1}, 0)
        self.assertEqual(result['missing_category'], 'equal_registered_coverage_tie')

    def test_duplicate_segments_can_change_sum_winner_but_not_union_winner(self):
        result = coverage_audit([segment(0, .7, 'x'), segment(0, .7, 'x'), segment(0, 1, 'y')],
                                {'x': 'A', 'y': 'B'}, {'start': 0, 'end': 1}, 0)
        self.assertEqual(result['independent_sum_prediction'], 'A')
        self.assertEqual(result['independent_union_prediction'], 'B')
        self.assertAlmostEqual(result['duplicate_registered_seconds'], .7)
        self.assertAlmostEqual(union_length([(0, 1), (.2, .3), (.8, 2), (3, 4)]), 3)

    def test_text_evidence_requires_whole_tokens_and_nonempty_target(self):
        self.assertFalse(contiguous_tokens([], ['hello']))
        self.assertFalse(contiguous_tokens(['he'], ['hello']))
        self.assertTrue(contiguous_tokens(['a', 'b'], ['x', 'a', 'b', 'c']))


if __name__ == '__main__': unittest.main()
