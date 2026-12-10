import unittest

from analyze_notsofar_colab import group_counts, paired_invariance
from evaluate_submission import CONDITIONS


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.truth = [{'clip_id': 'synthetic', 'utterances': [
            {'segment_id': key, 'speaker': 'A'} for key in ('right', 'wrong', 'missing', 'flip')]}]
        self.table = {(c, 'synthetic'): {'right': 'A', 'wrong': 'B', 'missing': None,
                                       'flip': 'A' if i else 'B'}
                      for i, c in enumerate(CONDITIONS)}

    def test_stable_wrong_and_missing_are_not_invariant_correct(self):
        report = group_counts(self.table, self.truth, lambda u: True)
        self.assertEqual(report['invariant_correct'], 1)
        self.assertEqual(report['same_wrong_all_conditions'], 2)
        self.assertEqual(report['flipped'], 1)
        self.assertEqual(report['missing_runs'], 10)
        self.assertEqual(report['correct_runs'], 19)

    def test_paired_comparison_counts_unique_utterances_and_regressions(self):
        alternative = {key: {**value, 'right': 'B', 'wrong': 'A'} for key, value in self.table.items()}
        report = paired_invariance(self.table, alternative, self.truth, lambda u: True)
        self.assertEqual(report, {'lost': 1, 'gained': 1, 'neither_correct': 2})
        self.assertEqual(sum(report.values()), 4)

    def test_empty_subset_has_no_fabricated_zero_accuracy(self):
        report = group_counts(self.table, self.truth, lambda u: False)
        self.assertEqual(report['utterances'], 0)
        self.assertIsNone(report['invariant_accuracy'])
        self.assertIsNone(report['mean_accuracy'])


if __name__ == '__main__':
    unittest.main()
