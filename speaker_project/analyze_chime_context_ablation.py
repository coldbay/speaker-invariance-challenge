"""Summarize frozen context variants on common word denominators."""
from collections import Counter
from pathlib import Path

import numpy as np

from chime_context_ablation import ROOT
from run_chime_soft_end_comparison import read, save, sha, boundary_difference


def main():
    plan = read(ROOT/'plan.private.json'); outputs = read(ROOT/'alignments.private.json')
    results = {(r['case_id'], r['margin_seconds']): r['alignment'] for r in outputs}
    expected = {(r['case_id'], m) for r in plan['rows'] for m in plan['margins_seconds']}
    if set(results) != expected or len(outputs) != len(expected): raise ValueError('Incomplete or duplicate ablation results')
    summary = {'version': plan['version'], 'automatic_acceptance': False, 'cohorts': {}}
    for cohort in sorted({r['cohort'] for r in plan['rows']}):
        rows = [r for r in plan['rows'] if r['cohort'] == cohort]
        common = [(r, i) for r in rows for i in range(len(r['canonical_words']))
                  if all(results[(r['case_id'], m)]['words'][i]['valid_interval'] for m in plan['margins_seconds'])]
        report = {'utterances': len(rows), 'unique_words': sum(len(r['canonical_words']) for r in rows),
                  'common_valid_words_all_conditions': len(common), 'conditions': {}}
        for margin in plan['margins_seconds']:
            alignments = [results[(r['case_id'], margin)] for r in rows]
            flags = Counter(f for a in alignments for w in a['words'] for f in w['flags'])
            item = {'zero_duration_words': sum(w['end'] == w['start'] for a in alignments for w in a['words']),
                'invalid_unique_words': sum(not w['valid_interval'] for a in alignments for w in a['words']),
                'flags': dict(flags), 'all_words_valid_utterances': sum(all(w['valid_interval'] for w in a['words']) for a in alignments)}
            item['new_zero_spans_from_positive_raw'] = sum(w['end'] == w['start'] and a['raw_timestamp_seconds'][2*i+1] > a['raw_timestamp_seconds'][2*i]
                for a in alignments for i, w in enumerate(a['words']))
            if cohort == 'completed_review_reference':
                # Use only manually touched words, not unchanged CTC words as self-agreement gold.
                from chime_expanded_validation import PILOT
                original = {r['case_id']: r for r in read(PILOT/'pilot/alignment_proposals.private.json')['rows']}
                touched = [(r, i) for r, i in common if r['status'] == 'reviewed_draft'
                           and boundary_difference(original[r['case_id']]['words'], r['words'])[i] > .001]
                differences = [max(abs(results[(r['case_id'], margin)]['words'][i][k]-r['words'][i][k]) for k in ('start', 'end')) for r, i in touched]
                item.update(common_touched_reference_words=len(touched),
                    touched_max_boundary_difference_median_seconds=float(np.median(differences)) if differences else None,
                    touched_max_boundary_difference_over_200ms=sum(d > .200001 for d in differences))
            report['conditions'][str(margin)] = item
        report['common_word_max_boundary_spread_over_100ms'] = sum(
            max(max(results[(r['case_id'], m)]['words'][i][k] for m in plan['margins_seconds'])-
                min(results[(r['case_id'], m)]['words'][i][k] for m in plan['margins_seconds']) for k in ('start', 'end')) > .100001 for r, i in common)
        summary['cohorts'][cohort] = report
    save(ROOT/'summary.json', summary)
    save(ROOT/'verification_manifest.json', {'files': {str(p): sha(p) for p in [ROOT/'plan.private.json', ROOT/'runtime.json',
        ROOT/'alignments.private.json', ROOT/'summary.json', Path('speaker_project/chime_context_ablation.py'), Path(__file__)]}})
    print(__import__('json').dumps(summary, indent=2))


if __name__ == '__main__': main()
