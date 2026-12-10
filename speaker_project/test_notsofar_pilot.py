from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit_candidate_metadata import Utterance, IntervalUnion, Meeting
from prepare_notsofar_pilot import label_candidate, write_slice, pcm
from make_pilot_condition_inputs import jobs
from notsofar_expand import choose_rooms, first_window


class NotsofarPilotTests(unittest.TestCase):
    def test_other_words_use_union_and_unresolved_context_cannot_be_clean(self):
        u = Utterance(0, 2, 'A', 'hello', [(0, 2)], True)
        union = IntervalUnion([(0, .5), (.25, .75)])
        group, reason = label_candidate(u, union, IntervalUnion([]), 0, 2)
        self.assertEqual(group, 'overlap_heavy'); self.assertIsNone(reason)
        group, reason = label_candidate(u, IntervalUnion([]), IntervalUnion([(1, 1.5)]), 0, 2)
        self.assertIsNone(group); self.assertEqual(reason, 'unresolved_word_context')

    def test_missing_own_word_times_and_clip_edge_are_not_scored(self):
        no_words = Utterance(0, 1, 'A', 'hello')
        self.assertEqual(label_candidate(no_words, IntervalUnion([]), IntervalUnion([]), 0, 2)[1], 'unresolved_word_context')
        u = Utterance(0, 2, 'A', 'hello', [(0, 2)], True)
        self.assertEqual(label_candidate(u, IntervalUnion([]), IntervalUnion([]), 1, 2)[1], 'clip_edge_context')

    def test_native_short_turn_is_not_merged_away(self):
        u = Utterance(1, 1.5, 'A', 'yes', [(1, 1.5)], True)
        self.assertEqual(label_candidate(u, IntervalUnion([]), IntervalUnion([]), 0, 2)[0], 'short_clean')

    def test_condition_jobs_include_short_targets_and_preserve_people(self):
        row = {'clip_id': 'x', 'registered_speakers': {'A': [], 'B': []},
               'segments': [{'segment_id': 'short', 'start': 0, 'end': .4}, {'segment_id': 'long', 'start': 1, 'end': 3}]}
        result = jobs([row])
        self.assertEqual(len(result), 10)
        self.assertTrue(all(j['target_segment_ids'] == ['short', 'long'] for j in result))
        self.assertEqual(result[0]['reference_order'], ['A', 'B'])
        self.assertEqual(result[-1]['reference_order'], ['B', 'A'])

    def test_condition_jobs_reject_duplicate_segment_ids(self):
        row = {'clip_id': 'x', 'registered_speakers': {'A': []}, 'segments': [{'segment_id': 'a'}, {'segment_id': 'a'}]}
        with self.assertRaises(ValueError): jobs([row])

    def test_pcm_slice_is_exact_and_out_of_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = bytes(range(256))*250
            with patch('prepare_notsofar_pilot.DATA', root):
                receipt = write_slice(raw, .5, 1., root/'a.wav')
                self.assertEqual(pcm(root/'a.wav'), raw[16000:32000])
                self.assertEqual(receipt['seconds'], .5)
                with self.assertRaises(ValueError): write_slice(raw, 0, 3, root/'bad.wav')

    def test_room_selection_maximizes_people_without_model_results(self):
        candidates = [{'room': f'R{i}', 'meeting_id': f'A{i}', 'speakers': ['A']} for i in range(4)]
        candidates.append({'room': 'R0', 'meeting_id': 'Z0', 'speakers': ['B']})
        chosen = choose_rooms(candidates)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len({r['room'] for r in chosen}), 4)
        self.assertEqual({s for r in chosen for s in r['speakers']}, {'A', 'B'})
        self.assertEqual(choose_rooms(candidates[::-1]), chosen)

    def test_window_requires_full_scored_turns_from_all_registered_people(self):
        utterances = [Utterance(a, b, s, 'yes', [(a, b)], True)
                      for s, a, b in [('A', 0., 1.), ('B', 10., 11.), ('C', 20., 21.), ('D', 59.8, 60.2)]]
        m = Meeting('notsofar', 'example', ['train'], 120, utterances, ['A', 'B', 'C', 'D'], {'Room': 'R'})
        window = first_window(m)
        self.assertEqual((window['source_start'], window['source_end']), (0, 120))

    def test_atomic_result_writer_creates_nested_job_directory(self):
        from evaluation_io import save, read
        # Managed Windows Temp may forbid rename; jobs use the writable workspace.
        temporary_root = Path(__file__).resolve().parents[1]/'.scratch/test_io'
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            path = Path(directory)/'jobs'/'condition'/'clip.json'
            save(path, {'completed': True})
            self.assertTrue(read(path)['completed'])
            self.assertFalse(path.with_name(path.name+'.partial').exists())


if __name__ == '__main__': unittest.main()
