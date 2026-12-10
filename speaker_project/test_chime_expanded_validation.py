import unittest

from chime_expanded_validation import choose
from chime_expanded_context import target_sensitivity, context_relevant


def row(i, share=0):
    return {'case_id': str(i), 'native_start': i, 'segment_overlap_proxy': share}


class ExpandedValidationTests(unittest.TestCase):
    def test_sampling_covers_both_pools_without_duplicates(self):
        rows = [row(i, 0 if i < 5 else .5) for i in range(10)]
        chosen = choose(rows)
        self.assertEqual([r['case_id'] for r in chosen], ['0', '4', '5', '9'])
        self.assertEqual(choose(rows[::-1]), chosen)

    def test_sampling_fills_shortage_and_small_speaker_is_not_inflated(self):
        self.assertEqual(len(choose([row(i) for i in range(8)])), 4)
        self.assertEqual(len(choose([row(1), row(2, .5)])), 2)
        self.assertEqual(choose([]), [])

    def test_context_union_counts_simultaneous_words_once(self):
        target = {'native_start': 0., 'native_end': 10.}
        context = [{'words': [{'start': 1., 'end': 4.}, {'start': 2., 'end': 5.}], 'unresolved': False}]
        result = target_sensitivity(target, context, 0)
        self.assertAlmostEqual(result['draft_overlap_fraction'], .4)
        self.assertEqual(result['draft_tier'], 'overlap_heavy')

    def test_unresolved_context_is_retained_with_existing_words(self):
        target = {'native_start': 0., 'native_end': 2.}
        context = [{'native_start': .5, 'native_end': 1.5, 'words': [{'start': .6, 'end': 1.}], 'unresolved': True}]
        result = target_sensitivity(target, context, .1)
        self.assertAlmostEqual(result['unresolved_other_speech_fraction'], .5)
        self.assertGreater(result['draft_overlap_fraction'], 0)

    def test_context_includes_neighboring_utterance_with_input_margin(self):
        target = {'speaker': 'A', 'native_start': 10., 'native_end': 11.}
        self.assertTrue(context_relevant(target, 'B', 9., 9.8))
        self.assertFalse(context_relevant(target, 'B', 9., 9.6))
        self.assertFalse(context_relevant(target, 'A', 10., 11.))

    def test_unknown_neighbor_cannot_look_like_verified_clean_context(self):
        target = {'native_start': 10., 'native_end': 11.}
        context = [{'native_start': 9.5, 'native_end': 9.8, 'words': [], 'unresolved': True}]
        result = target_sensitivity(target, context, 0)
        self.assertEqual(result['unresolved_other_speech_fraction'], 0)
        self.assertEqual(result['unresolved_context_candidates'], 1)
        self.assertGreater(result['unresolved_potential_input_support_fraction'], 0)

    def test_local_cache_reader_handles_chunk_boundaries_without_network(self):
        import tempfile
        from pathlib import Path
        from extend_chime_cached_context import CachedReader
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'00000.bin').write_bytes(b'abcd'); (root/'00001.bin').write_bytes(b'efgh')
            reader = CachedReader(root, 4)
            self.assertEqual(reader.read(3), b'abc')
            self.assertEqual(reader.read(4), b'defg')
            with self.assertRaises(ValueError): reader.read(2)


if __name__ == '__main__': unittest.main()
