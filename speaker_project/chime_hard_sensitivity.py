"""Conditional Hard sensitivity on provisional words; never official scores.

Excluding a listening reference does not delete its speech from overlap.
Unjudgeable/unaligned lexical speech is explicitly tracked as unresolved.
"""
import json
from pathlib import Path

from audit_candidate_metadata import IntervalUnion, classify


def sensitivity_band(start, end, intervals, unknown_intervals, delta):
    if end <= start or delta < 0:
        raise ValueError('Invalid sensitivity query')
    eroded = IntervalUnion((a+delta, b-delta) for a, b in intervals if b-a > 2*delta)
    expanded = IntervalUnion((max(0, a-delta), b+delta) for a, b in intervals)
    unknown = IntervalUnion(unknown_intervals)
    return {'perturbed_overlap_min': eroded.coverage(start, end)/(end-start),
            'perturbed_overlap_max': expanded.coverage(start, end)/(end-start),
            'unresolved_other_speech_fraction': unknown.coverage(start, end)/(end-start)}


def main():
    root = Path('.scratch/chime6_alignment_20261109')
    selected = root/'word_boundary_sample_20261110_v2'
    decision = json.loads((selected/'manifest.private.json').read_text())
    active = json.loads((selected/'active_review.private.json').read_text())['rows']
    excluded = json.loads((selected/'excluded_review.private.json').read_text())['rows']
    original = json.loads((root/'pilot/alignment_proposals.private.json').read_text())['rows']
    # Keep all original contextual speech, including the excluded references.
    reviewed = {r['case_id']: r for r in active+excluded}
    contextual = []
    for row in original:
        current = dict(row)
        if row['case_id'] in reviewed:
            current['words'] = reviewed[row['case_id']]['words']
        current['unresolved_lexical_reference'] = (row['reference'] != '[noise]' and
            (not current['words'] or reviewed.get(row['case_id'], {}).get('status') == 'unjudgeable'))
        contextual.append(current)
    assert set(decision['included_case_ids']) == {r['case_id'] for r in active}
    rows, summaries = [], {}
    for target in active:
        start, end, speaker = target['native_start'], target['native_end'], target['speaker']
        others = [r for r in contextual if r['speaker'] != speaker]
        intervals = [(w['start'], w['end']) for r in others for w in r['words']]
        unknown = [(r['native_start'], r['native_end']) for r in others if r['unresolved_lexical_reference']]
        baseline = IntervalUnion(intervals).coverage(start, end)/(end-start)
        item = {'case_id': target['case_id'],
                'original_review_number': decision['original_review_numbers'][target['case_id']],
                'reference_status': target['status'], 'baseline_draft_overlap_fraction': baseline,
                'baseline_draft_tier': classify(end-start, baseline), 'perturbations': {}}
        for delta in (.025, .05, .1):
            band = sensitivity_band(start, end, intervals, unknown, delta)
            lower = classify(end-start, band['perturbed_overlap_min'])
            upper = classify(end-start, band['perturbed_overlap_max'])
            band.update(min_tier=lower, max_tier=upper, tier_changes_with_perturbation=lower != upper,
                        hard_membership_changes_with_perturbation=(lower == 'main_like') != (upper == 'main_like'))
            item['perturbations'][str(delta)] = band
        rows.append(item)
    for delta in (.025, .05, .1):
        bands = [r['perturbations'][str(delta)] for r in rows]
        summaries[str(delta)] = {
            'samples': len(rows), 'tier_sensitive': sum(b['tier_changes_with_perturbation'] for b in bands),
            'hard_membership_sensitive': sum(b['hard_membership_changes_with_perturbation'] for b in bands),
            'unresolved_other_speech': sum(b['unresolved_other_speech_fraction'] > 1e-8 for b in bands)}
    result = {'version': 'chime-draft-hard-sensitivity-v1-not-gold',
              'selection_version': decision['version'], 'native_utterance_edges_fixed': True,
              'excluded_references_retained_as_context': [r['case_id'] for r in excluded],
              'warning': 'Perturbation ranges are scenarios, not validated error bounds or confidence intervals.',
              'unreviewed_context_word_timings_are_provisional': True,
              'noise_tag_policy_for_this_diagnostic': 'exact [noise] supplies no lexical words; other unresolved speech flagged',
              'official_hard_count': None, 'summary': summaries, 'rows': rows}
    out = Path('.scratch/chime6_sync_20261110/comparison'); out.mkdir(parents=True, exist_ok=True)
    (out/'S01_hard_sensitivity.private.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
