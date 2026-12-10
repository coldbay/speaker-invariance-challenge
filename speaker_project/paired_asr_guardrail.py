"""Candidate ASR preservation rule; not an adopted leaderboard policy.

Compare each condition with the same condition of a frozen baseline. A caller
must supply the complete expected condition list and a nonnegative allowance.
Use exact rational comparisons so equality at the boundary passes reliably.
"""
from fractions import Fraction
import math


def paired_asr_guardrail(candidate, baseline, conditions, allowance=None):
    if len(conditions) != len(set(conditions)) or not conditions:
        raise ValueError('Expected conditions must be nonempty and unique')
    if set(candidate) != set(conditions) or set(baseline) != set(conditions):
        return {'status': 'incomplete_or_unexpected_conditions', 'eligible': False}
    excess = {}
    for condition in conditions:
        a, b = candidate[condition], baseline[condition]
        for row in (a,b):
            if any(type(row.get(k)) is not int for k in ('errors','length')) or row['errors'] < 0 or row['length'] <= 0:
                return {'status':'invalid_asr_counts','eligible':False}
        if a['length'] != b['length']:
            return {'status':'different_reference_word_counts','eligible':False}
        excess[condition] = Fraction(a['errors'],a['length'])-Fraction(b['errors'],b['length'])
    worst = max(excess.values())
    diagnostics = {'worst_excess_error_rate':float(worst),
                   'per_condition_excess_error_rate':{c:float(v) for c,v in excess.items()}}
    if allowance is None: return {'status':'not_configured','eligible':None,**diagnostics}
    if isinstance(allowance,bool) or not math.isfinite(allowance) or allowance < 0:
        raise ValueError('Allowance must be a finite nonnegative fraction')
    passed = worst <= Fraction(str(allowance))
    return {'status':'pass' if passed else 'above_baseline_allowance','eligible':passed,
            'allowance':allowance,**diagnostics}
