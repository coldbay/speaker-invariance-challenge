import copy
import unittest

from expand_notsofar_meetings_v2 import validate_split_plan


class ExpansionIsolationTests(unittest.TestCase):
    def setUp(self):
        self.plan = {'windows': [
            {'meeting_id': 'pub', 'split': 'public_candidate', 'speakers': ['a','b','c','d'], 'source_start': 0,'source_end':60},
            {'meeting_id': 'priv', 'split': 'private_candidate', 'speakers': ['e','f','g','h'], 'source_start': 0,'source_end':60}],
            'enrollment_meetings_reserved_whole': ['enroll'], 'pilot_source_meetings_excluded_from_final_evaluation': ['pilot'],
            'enrollment': [{'speaker': s} for s in 'abcdefgh']}

    def test_valid_plan_has_disjoint_speaker_components(self):
        people = validate_split_plan(self.plan)
        self.assertEqual(len(people['public_candidate']),4)
        self.assertFalse(people['private_candidate'] & people['public_candidate'])

    def test_source_meeting_cannot_be_scored_twice(self):
        self.plan['windows'].append(copy.deepcopy(self.plan['windows'][0]))
        with self.assertRaises(ValueError): validate_split_plan(self.plan)

    def test_enrollment_and_pilot_meetings_are_never_scored(self):
        for reserved in ('enroll','pilot'):
            plan = copy.deepcopy(self.plan);plan['windows'][0]['meeting_id'] = reserved
            with self.assertRaises(ValueError): validate_split_plan(plan)

    def test_speaker_overlap_and_missing_enrollment_are_rejected(self):
        plan = copy.deepcopy(self.plan);plan['windows'][1]['speakers'][0] = 'a'
        with self.assertRaises(ValueError): validate_split_plan(plan)
        self.plan['enrollment'].pop()
        with self.assertRaises(ValueError): validate_split_plan(self.plan)


if __name__ == '__main__': unittest.main()
