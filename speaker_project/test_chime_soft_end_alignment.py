"""Independent exhaustive checks for the terminal-prior dynamic program."""
import itertools
import unittest

import numpy as np

from chime_ctc_pilot import ctc_viterbi, word_intervals
from chime_soft_end_alignment import (
    make_prior, end_prior_viterbi, path_acoustic_score, align_with_end_prior,
)
from run_chime_soft_end_comparison import last_word_unrepaired, boundary_difference


def collapse(seq):
    return [v for i, v in enumerate(seq) if v and (i == 0 or v != seq[i-1])]


class SoftEndAlignmentTests(unittest.TestCase):
    def test_matches_exhaustive_terminal_penalty_once(self):
        rng = np.random.default_rng(31)
        for target in [[1], [1, 2], [1, 1]]:
            probs = rng.random((5, 3)); probs /= probs.sum(axis=1, keepdims=True)
            lp = np.log(probs); prior = np.array([-.1, -.4, -1, -2, -3])
            path = end_prior_viterbi(lp, target, prior)
            labels = [0]
            for token in target: labels.extend([token, 0])
            emitted = [labels[state] for state in path]
            self.assertEqual(collapse(emitted), target)
            final = max(t for t, token in enumerate(emitted) if token)
            actual = path_acoustic_score(lp, target, path)+prior[final]
            best = max(sum(lp[t, token] for t, token in enumerate(seq))+
                       prior[max(t for t, token in enumerate(seq) if token)]
                       for seq in itertools.product(range(3), repeat=5) if collapse(seq) == target)
            self.assertAlmostEqual(actual, best, places=10)

    def test_zero_prior_reproduces_original_path(self):
        rng = np.random.default_rng(41)
        for _ in range(20):
            lp = np.log(rng.uniform(.01, 1, (12, 4)))
            self.assertTrue(np.array_equal(end_prior_viterbi(lp, [1, 1, 2, 3], np.zeros(12)),
                                           ctc_viterbi(lp, [1, 1, 2, 3])))

    def test_zero_cap_reproduces_original_word_intervals(self):
        logits = np.random.default_rng(9).normal(size=(30, 5))
        vocab = {'<pad>': 0, 'A': 1, 'B': 2, '|': 3, 'C': 4}
        result = align_with_end_prior(logits, ['AB', 'CC'], vocab, 7, 7.7, [7.4], 0)
        expected = word_intervals(logits, ['AB', 'CC'], vocab, 7, 7.7)
        self.assertEqual(result['words'], expected)
        self.assertEqual(result['path_changed_frames'], 0)

    def test_acoustic_loss_bound_and_repeated_letters(self):
        rng = np.random.default_rng(22)
        for _ in range(20):
            result = align_with_end_prior(rng.normal(size=(25, 3)), ['AA'],
                                         {'<pad>': 0, 'A': 1, '|': 2}, 0, .6, [.15], 2)
            self.assertLessEqual(result['acoustic_log_score_loss'], 2+1e-6)
            self.assertGreater(result['words'][0]['end'], result['words'][0]['start'])

    def test_prior_is_flat_near_anchor_and_bounded(self):
        prior = make_prior([0, 1, 1.05, 1.12, 3], [1, 1.04], cap=4)
        self.assertTrue(np.all(prior <= 0)); self.assertTrue(np.all(prior >= -4))
        self.assertEqual(prior[1], 0); self.assertEqual(prior[2], 0)

    def test_last_frame_finish_and_impossible_reference(self):
        self.assertEqual(end_prior_viterbi(np.array([[-4., 0.]]), [1], [-2]).tolist(), [1])
        with self.assertRaises(ValueError):
            end_prior_viterbi(np.zeros((2, 2)), [1, 1], np.zeros(2))

    def test_invalid_prior_rejected(self):
        for prior in [[0], [0, .1], [0, float('nan')]]:
            with self.assertRaises(ValueError): end_prior_viterbi(np.zeros((2, 2)), [1], prior)
        for cap in [float('nan'), float('inf')]:
            with self.assertRaises(ValueError): make_prior([0, 1], [1], cap=cap)

    def test_anchor_must_be_valid_and_native_unrepaired(self):
        from copy import deepcopy
        alignment = {'words': [{'valid_interval': True}], 'raw_timestamp_seconds': [.16, .32],
                     'decoded_relative_items': [{'start_time': .16, 'end_time': .32}]}
        self.assertTrue(last_word_unrepaired(alignment))
        invalid = deepcopy(alignment); invalid['words'][-1]['valid_interval'] = False
        self.assertFalse(last_word_unrepaired(invalid))
        repaired = deepcopy(alignment); repaired['decoded_relative_items'][-1]['start_time'] = .24
        self.assertFalse(last_word_unrepaired(repaired))

    def test_pairwise_comparison_rejects_changed_reference(self):
        with self.assertRaises(ValueError):
            boundary_difference([{'word': 'A'}], [{'word': 'B'}])


if __name__ == '__main__':
    unittest.main()
