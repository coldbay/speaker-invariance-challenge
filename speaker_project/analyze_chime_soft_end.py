"""Paired diagnostics for bounded terminal priors, never accuracy scores."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_chime_soft_end_comparison import ROOT, boundary_difference, read, save, sha


def main():
    rows = read(ROOT/'alignments.private.json')
    plan = read(ROOT/'comparison_plan.private.json')
    if len(rows) != len(plan['jobs']): raise ValueError('Incomplete planned run')
    actual = {(r['case_id'], r['channel'], r['cohort']) for r in rows}
    expected = {(r['case_id'], r['channel'], r['cohort']) for r in plan['jobs']}
    if actual != expected or len(actual) != len(rows): raise ValueError('Cohort changed or duplicated')
    summary = {'version': plan['version'], 'gold': False, 'official_hard_count': None,
               'automatic_annotation_updates': 0, 'cohorts': {}}
    for cohort in sorted({r['cohort'] for r in rows}):
        group = [r for r in rows if r['cohort'] == cohort]
        report = {'unique_utterances': len({r['case_id'] for r in group}), 'channel_runs': len(group), 'caps': {}}
        for cap in ('0', '2', '4'):
            variants = [r['variants'][cap] for r in group]
            for r, a in zip(group, variants):
                words = a['words']
                boundary_difference(r['variants']['0']['words'], words)
                if any(not np.isfinite(w['start']+w['end']) or w['end'] <= w['start']
                       or w['start'] < r['input_start']-1e-6 or w['end'] > r['input_end']+1e-6 for w in words):
                    raise ValueError('Invalid word interval')
                if any(b['start'] < a['end']-1e-6 for a, b in zip(words, words[1:])):
                    raise ValueError('Overlapping consecutive CTC words')
                if a['acoustic_log_score_loss'] > float(cap)+1e-4: raise ValueError('Acoustic loss bound failed')
            terminal_changes = [abs(r['variants']['0']['words'][-1]['end']-a['words'][-1]['end']) for r, a in zip(group, variants)]
            channel_reports = {}
            for channel in sorted({r['channel'] for r in group}):
                channel_rows = [r for r in group if r['channel'] == channel]
                with_proxy = [r for r in channel_rows if r['related_falign_end_proxy'] is not None]
                channel_reports[channel] = {'runs': len(channel_rows),
                    'terminal_moved': sum(abs(r['variants'][cap]['words'][-1]['end']-r['variants']['0']['words'][-1]['end']) > 1e-6 for r in channel_rows),
                    'proxy_available': len(with_proxy),
                    'terminal_over_falign_100ms_proxy': sum(r['variants'][cap]['words'][-1]['end']-r['related_falign_end_proxy'] > .100001 for r in with_proxy)}
            result = {'path_changed_runs': sum(a['path_changed_frames'] > 0 for a in variants),
                'terminal_changed_runs': sum(d > 1e-6 for d in terminal_changes),
                'max_terminal_move_seconds': max(terminal_changes, default=0),
                'max_acoustic_log_score_loss': max(a['acoustic_log_score_loss'] for a in variants),
                'prefix_before_last_two_moved_runs': sum(bool(a['moved_prefix_before_last_two']) for a in variants),
                'channels': channel_reports}
            if cohort == 'dev_consensus':
                indexed = defaultdict(dict)
                for r in group: indexed[r['case_id']][r['channel']] = r['variants'][cap]['words']
                differences = [d for channels in indexed.values() for d in boundary_difference(channels['near_left'], channels['near_right'])]
                result['near_common_words'] = len(differences)
                result['near_word_max_boundary_difference_over_100ms'] = sum(d > .100001 for d in differences)
                result['near_word_max_boundary_difference_median_seconds'] = float(np.median(differences))
            else:
                differences = [d for a in variants for d in a['provisional_reference_max_boundary_differences']]
                edited = [a['provisional_reference_max_boundary_differences'][i] for a in variants for i in a['actually_edited_word_indices']]
                result['provisional_reference_words'] = len(differences)
                result['provisional_reference_median_max_boundary_difference_seconds'] = float(np.median(differences))
                result['actually_edited_words'] = len(edited)
                result['edited_reference_median_max_boundary_difference_seconds'] = float(np.median(edited)) if edited else None
                result['edited_reference_over_200ms'] = sum(d > .200001 for d in edited)
            report['caps'][cap] = result
        summary['cohorts'][cohort] = report
    proposals = []
    for row in rows:
        old, new = row['variants']['0'], row['variants']['4']
        lower, upper = min(row['anchor_ends'])-.08, max(row['anchor_ends'])+.08
        end = new['words'][-1]['end']
        proposals.append({'case_id': row['case_id'], 'channel': row['channel'], 'cohort': row['cohort'],
            'old_words': old['words'], 'proposed_words': new['words'], 'anchor_end_band': [lower, upper],
            'remaining_end_distance_outside_band_seconds': max(0, lower-end, end-upper),
            'moved_word_indices': new['moved_word_indices'],
            'decision': 'retain_as_unverified_alternative' if new['path_changed_frames'] else 'unresolved_no_path_change',
            'automatic_acceptance': False, 'additional_user_listening_requested': False})
    save(ROOT/'review_proposals.private.json', proposals)
    save(ROOT/'summary.json', summary)
    paths = [ROOT/'comparison_plan.private.json', ROOT/'run_metadata.json', ROOT/'alignments.private.json', ROOT/'summary.json',
             ROOT/'review_proposals.private.json', Path(__file__), Path('speaker_project/chime_soft_end_alignment.py'),
             Path('speaker_project/run_chime_soft_end_comparison.py'), Path('speaker_project/test_chime_soft_end_alignment.py')]
    save(ROOT/'verification_manifest.json', {'files': {str(p): sha(p) for p in paths}, 'checks':
        ['planned cohort and complete runs', 'baseline reproduction at each inference', 'fixed words and positive ordered in-input intervals',
         'bounded acoustic score loss', 'original annotations untouched; no automatic acceptance']})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
