import unittest

from paired_asr_guardrail import paired_asr_guardrail


class PairedAsrGuardrailTests(unittest.TestCase):
    def setUp(self):
        self.conditions=['a','b']
        self.baseline={c:{'errors':100,'length':1000} for c in self.conditions}

    def test_exact_allowance_boundary_passes_and_one_more_error_fails(self):
        candidate={'a':{'errors':150,'length':1000},'b':{'errors':100,'length':1000}}
        self.assertTrue(paired_asr_guardrail(candidate,self.baseline,self.conditions,.05)['eligible'])
        candidate['a']['errors']+=1
        self.assertFalse(paired_asr_guardrail(candidate,self.baseline,self.conditions,.05)['eligible'])

    def test_good_condition_cannot_hide_another_conditions_degradation(self):
        candidate={'a':{'errors':0,'length':1000},'b':{'errors':151,'length':1000}}
        self.assertFalse(paired_asr_guardrail(candidate,self.baseline,self.conditions,.05)['eligible'])

    def test_improvement_and_unconfigured_allowance(self):
        candidate={c:{'errors':90,'length':1000} for c in self.conditions}
        self.assertTrue(paired_asr_guardrail(candidate,self.baseline,self.conditions,0)['eligible'])
        self.assertIsNone(paired_asr_guardrail(candidate,self.baseline,self.conditions)['eligible'])

    def test_missing_or_extra_conditions_are_rejected(self):
        for candidate in ({'a':self.baseline['a']},{**self.baseline,'c':self.baseline['a']}):
            self.assertFalse(paired_asr_guardrail(candidate,self.baseline,self.conditions,.05)['eligible'])

    def test_invalid_counts_or_different_reference_are_rejected(self):
        for counts in ({'errors':-1,'length':1000},{'errors':True,'length':1000},
                       {'errors':1,'length':0},{'errors':1,'length':999}):
            candidate={**self.baseline,'a':counts}
            self.assertFalse(paired_asr_guardrail(candidate,self.baseline,self.conditions,.05)['eligible'])

    def test_invalid_allowance_is_rejected(self):
        for allowance in (-.01,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):
                paired_asr_guardrail(self.baseline,self.baseline,self.conditions,allowance)

    def test_error_rate_can_exceed_one_due_to_insertions(self):
        counts={c:{'errors':1200,'length':1000} for c in self.conditions}
        self.assertTrue(paired_asr_guardrail(counts,counts,self.conditions,0)['eligible'])


if __name__=='__main__':unittest.main()
