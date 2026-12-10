"""Prevent zero spans or mismatched words from becoming successful annotations."""
import unittest

from run_qwen_alignment_comparison import validate_word_spans, source_case_words
from analyze_qwen_alignment import valid, boundary_difference


class QwenAlignmentTests(unittest.TestCase):
    def test_zero_duration_retained_and_invalid(self):
        result = validate_word_spans([{'text': 'I', 'start_time': .08, 'end_time': .08}], ['I'], 7, 8)
        self.assertEqual(result['status'], 'contains_invalid_intervals')
        self.assertEqual(result['words'][0]['start'], result['words'][0]['end'])
        self.assertFalse(valid(result['words'][0]))

    def test_token_mismatch_not_silently_zipped(self):
        result = validate_word_spans([{'text': 'HI', 'start_time': 0, 'end_time': .16}], ['HI', 'THERE'], 0, 1)
        self.assertEqual(result['status'], 'reference_token_mismatch')
        self.assertEqual(result['words'], [])
        self.assertEqual(len(result['decoded']), 1)

    def test_case_and_contraction_preserved(self):
        result = validate_word_spans([{'text': "I'm", 'start_time': .08, 'end_time': .24}], ["I'M"], 3, 4)
        self.assertTrue(valid(result['words'][0]))
        self.assertAlmostEqual(result['words'][0]['start'], 3.08)
        self.assertAlmostEqual(result['words'][0]['end'], 3.24)

    def test_outside_input_is_not_clipped_into_success(self):
        result = validate_word_spans([{'text': 'A', 'start_time': 0, 'end_time': 1.12}], ['A'], 2, 3)
        self.assertEqual(result['words'][0]['end'], 3.12)
        self.assertFalse(valid(result['words'][0]))
        self.assertIn('outside_audio_input', result['words'][0]['flags'])

    def test_reversed_and_nonfinite_intervals_invalid(self):
        for start, end in [(.24, .08), (float('nan'), .24)]:
            result = validate_word_spans([{'text': 'A', 'start_time': start, 'end_time': end}], ['A'], 0, 1)
            self.assertFalse(valid(result['words'][0]))

    def test_max_boundary_difference_catches_late_end(self):
        self.assertAlmostEqual(boundary_difference({'start': 1, 'end': 2}, {'start': 1.02, 'end': 2.4}), .4)

    def test_source_case_preserves_reference_units(self):
        self.assertEqual(source_case_words("I'm hungry. [laughs]", ["I'M", 'HUNGRY']), ["I'm", 'hungry'])
        with self.assertRaises(ValueError): source_case_words('one word', ['ONE'])


if __name__ == '__main__':
    unittest.main()
