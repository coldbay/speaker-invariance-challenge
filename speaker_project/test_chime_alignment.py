"""Protect fixed denominators, CTC repeated letters and timing provenance."""
from collections import Counter
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_candidate_metadata import Meeting, Utterance
from audit_chime_falign import compare_session, load_falign, select_review
from chime_ctc_pilot import ctc_viterbi, normalize_reference, word_intervals


def collapse(values, blank=0):
    return [v for i, v in enumerate(values) if v != blank and (i == 0 or v != values[i-1])]


class AlignmentTests(unittest.TestCase):
    def test_ctc_path_matches_exhaustive_search(self):
        rng = np.random.default_rng(6)
        for target in [[1], [1, 2], [1, 1]]:
            p = rng.random((5, 3)); p /= p.sum(axis=1, keepdims=True); lp = np.log(p)
            path = ctc_viterbi(lp, target)
            expanded = [0]
            for value in target: expanded.extend([value, 0])
            emitted = [expanded[s] for s in path]
            self.assertEqual(collapse(emitted), target)
            actual = sum(lp[t, v] for t, v in enumerate(emitted))
            best = max(sum(lp[t, v] for t, v in enumerate(seq))
                       for seq in itertools.product(range(3), repeat=5) if collapse(seq) == target)
            self.assertAlmostEqual(actual, best, places=10)

    def test_repeated_labels_require_blank(self):
        with self.assertRaises(ValueError): ctc_viterbi(np.zeros((2, 2)), [1, 1])
        p = ctc_viterbi(np.zeros((3, 2)), [1, 1])
        self.assertEqual(p.tolist(), [1, 2, 3])

    def test_long_reference_does_not_overflow_backtrack(self):
        target = [1, 2]*70
        p = ctc_viterbi(np.zeros((150, 3)), target)
        self.assertGreater(max(p), 127)

    def test_normalization_records_noise_and_rejects_digits(self):
        self.assertEqual(normalize_reference("Well, I'm here. [laughs]"),
                         (['WELL', "I'M", 'HERE'], ['[laughs]']))
        for text in ['20 people', 'café', '[inaudible]']:
            with self.assertRaises(ValueError): normalize_reference(text)

    def test_alignment_keeps_reference_and_absolute_grid(self):
        vocab = {'<pad>': 0, 'A': 1, '|': 2, 'B': 3}
        logits = np.full((6, 4), -10.0)
        for t, token in enumerate([0, 1, 0, 2, 3, 0]): logits[t, token] = 10
        words = word_intervals(logits, ['A', 'B'], vocab, 7, 7.12)
        self.assertEqual([w['word'] for w in words], ['A', 'B'])
        self.assertAlmostEqual(words[0]['start'], 7.0225)
        self.assertAlmostEqual(words[-1]['end'], 7.1025)
        self.assertTrue(all(7 <= w['start'] < w['end'] <= 7.12 for w in words))

    def test_derived_split_does_not_replace_original_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'eval').mkdir()
            rows = [{'session_id': 'S19', 'speaker': 'P1', 'start_time': '1',
                     'end_time': '2', 'words': 'placeholder'},
                    {'session_id': 'S19', 'speaker': 'P1', 'start_time': '2',
                     'end_time': '2', 'words': 'placeholder'}]
            (root/'eval/S19.json').write_text(json.dumps(rows))
            derived = load_falign(root)['S19']
            self.assertEqual(derived['quality']['zero_duration_rows_excluded'], 1)
            m = Meeting('chime6', 'S19', ['train'], 3,
                        [Utterance(0, 3, 'P1', 'yes'), Utterance(1, 2, 'P2', 'no')], ['P1', 'P2'], {})
            audit, cases = compare_session(m, derived)
            self.assertEqual(audit['original_split'], 'train')
            self.assertEqual(audit['derived_folder'], 'eval')
            self.assertEqual(len(cases), 2)  # Derived segmentation cannot change native denominator.
            self.assertEqual(cases[0]['falign_own_coverage'], 1/3)

    def test_unknown_derived_speaker_is_error(self):
        m = Meeting('chime6', 'S01', ['eval'], 1, [], ['P1'], {})
        with self.assertRaises(ValueError):
            compare_session(m, {'split': 'eval', 'quality': Counter(),
                                'rows': [{'speaker': 'other', 'start': 0, 'end': 1}]})

    def test_review_cases_are_unique(self):
        c = {'case_id': 'x', 'session': 'S01', 'start': 0, 'duration': .5,
             'original_proxy_tier': 'short_overlap', 'falign_proxy_tier': 'short_clean',
             'falign_own_coverage': 0, 'falign_segment_overlap': 0}
        self.assertEqual(len(select_review([c, c])), 1)


if __name__ == '__main__':
    unittest.main()
