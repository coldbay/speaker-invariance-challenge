"""Paired diagnostics for two alignment models; no automatic gold labels."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np

from compare_chime_official_alignment import describe

ROOT = Path('.scratch/chime6_second_aligner_20261110')


def valid(word):
    return bool(word and word.get('valid_interval', True) and np.isfinite(word['start'])
                and np.isfinite(word['end']) and word['end'] > word['start'])


def boundary_difference(a, b):
    return max(abs(a[key]-b[key]) for key in ('start', 'end'))


def summarize_deviation(values):
    return {'distribution': describe(values), 'over_100ms': sum(v > .1000001 for v in values),
            'over_200ms': sum(v > .2000001 for v in values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-name', default='results_fp32_source')
    args = parser.parse_args()
    out = ROOT/args.output_name
    current = json.loads((out/'dev_alignments.private.json').read_text())
    baseline = json.loads(Path('.scratch/chime6_sync_20261110/comparison/alignments.private.json').read_text())
    by_old = {r['case_id']: r for r in baseline}
    if [r['case_id'] for r in current] != [r['case_id'] for r in baseline]:
        raise ValueError('Independent model did not finish the identical dev cohort')
    metadata = json.loads((out/'run_metadata.json').read_text())
    summary = {'version': 'paired-ctc-qwen-diagnostics-v1', 'run_version': metadata['version'],
               'native_utterances': len(current), 'unique_reference_words': 262,
               'new_model_timestamp_grid_ms': metadata['native_timestamp_grid_ms'],
               'new_model_runtime_quantization': metadata['quantization'], 'channels': {},
               'word_accuracy_measured': False, 'official_scores_modified': False,
               'warning': 'Compare same valid subsets; invalid spans are reported, never counted as correct.'}
    flagged, paired, terminal_candidates = [], [], []
    for name in ('far_array', 'near_left', 'near_right'):
        nonpositive = outside = missing = fixed_edges = valid_count = 0
        raw_zero = raw_reversed = decoded_zero = repair_zero = 0
        tail_pairs, differences = [], []
        for row in current:
            new = row['channels'][name]; old = by_old[row['case_id']]['channels'][name]
            expected = old['words']; words = new['words']
            if not words:
                missing += len(expected); continue
            if [w['word'] for w in words] != [w['word'] for w in expected]:
                raise ValueError('Reference tokens differ in comparison')
            raw = new['raw_timestamp_seconds']
            fixed = new['decoded_relative_items']
            fixed_values = [v for item in fixed for v in (item['start_time'], item['end_time'])]
            fixed_edges += sum(abs(a-b) > .0001 for a, b in zip(raw, fixed_values))
            for i, (a, b) in enumerate(zip(expected, words)):
                nonpositive += b['end'] <= b['start']
                raw_zero += raw[2*i] == raw[2*i+1]
                raw_reversed += raw[2*i+1] < raw[2*i]
                decoded_zero += b['end'] == b['start']
                repair_zero += b['end'] == b['start'] and raw[2*i] != raw[2*i+1]
                outside += 'outside_audio_input' in b.get('flags', [])
                valid_count += valid(b)
                if valid(a) and valid(b):
                    difference = boundary_difference(a, b); differences.append(difference)
                    reason = 'cross_model_difference_over200ms' if difference > .2000001 else None
                else:
                    difference, reason = None, 'invalid_new_interval'
                if reason:
                    flagged.append({'case_id': row['case_id'], 'channel': name, 'word_index': i,
                        'word': b['word'], 'reason': reason, 'baseline_interval': [a['start'], a['end']],
                        'new_interval': [b['start'], b['end']], 'difference_seconds': difference})
            if valid(expected[-1]) and valid(words[-1]) and old['related_falign_end'] is not None:
                edge = old['related_falign_end']
                tail_pairs.append((max(0, expected[-1]['end']-edge), max(0, words[-1]['end']-edge)))
        summary['channels'][name] = {'reference_words': sum(len(r['channels'][name]['words']) for r in baseline),
            'new_valid_intervals': int(valid_count), 'new_nonpositive_intervals': int(nonpositive),
            'new_outside_input_intervals': int(outside), 'missing_reference_words': missing,
            'raw_zero_intervals': int(raw_zero), 'raw_reversed_intervals': int(raw_reversed),
            'decoded_zero_intervals': int(decoded_zero), 'new_zero_intervals_after_native_repair': int(repair_zero),
            'native_repaired_timestamp_edges': fixed_edges,
            'common_valid_terminal_cases': len(tail_pairs),
            'tail_over20ms_on_common_valid': {'ctc': sum(a > .0200001 for a, b in tail_pairs),
                                            'qwen': sum(b > .0200001 for a, b in tail_pairs)},
            'tail_over100ms_on_common_valid': {'ctc': sum(a > .1000001 for a, b in tail_pairs),
                                             'qwen': sum(b > .1000001 for a, b in tail_pairs)},
            'tail_gap_seconds_on_common_valid': {'ctc': describe([a for a, b in tail_pairs]),
                                               'qwen': describe([b for a, b in tail_pairs])},
            'cross_model_boundary_difference_seconds': summarize_deviation(differences)}
    old_disagreements, new_disagreements = [], []
    for row in current:
        old = by_old[row['case_id']]
        all_words = [old['channels'][c]['words'] for c in ('near_left', 'near_right')]
        all_words += [row['channels'][c]['words'] for c in ('near_left', 'near_right')]
        for i, words in enumerate(zip(*all_words)):
            if not all(valid(w) for w in words): continue
            old_diff, new_diff = boundary_difference(words[0], words[1]), boundary_difference(words[2], words[3])
            old_disagreements.append(old_diff); new_disagreements.append(new_diff)
            paired.append({'case_id': row['case_id'], 'word_index': i, 'word': words[0]['word'],
                           'ctc_near_channel_difference_seconds': old_diff,
                           'qwen_near_channel_difference_seconds': new_diff})
    summary['near_channel_disagreement_common_valid'] = {'common_valid_words': len(paired),
        'ctc': summarize_deviation(old_disagreements), 'qwen': summarize_deviation(new_disagreements)}
    for row in current:
        old = by_old[row['case_id']]
        near_words = [row['channels'][ch]['words'] for ch in ('near_left', 'near_right')]
        old_words = [old['channels'][ch]['words'] for ch in ('near_left', 'near_right')]
        if not all(near_words) or not all(valid(w[-1]) for w in near_words): continue
        ends = [w[-1]['end'] for w in near_words]
        if max(ends)-min(ends) > .1000001: continue
        old_tails = [old['channels'][ch]['last_word_end_after_falign_seconds'] for ch in ('near_left', 'near_right')]
        if not any(t is not None and t > .1000001 for t in old_tails): continue
        if not any(old_w[-1]['end']-new_w[-1]['end'] > .1000001 for old_w, new_w in zip(old_words, near_words)): continue
        terminal_candidates.append({'case_id': row['case_id'], 'word': near_words[0][-1]['word'],
            'ctc_intervals': [[w[-1]['start'], w[-1]['end']] for w in old_words],
            'qwen_intervals': [[w[-1]['start'], w[-1]['end']] for w in near_words],
            'qwen_end_range_seconds': [min(ends), max(ends)],
            'native_repair_changed_last_word': [any(abs(raw-decoded) > .0001
                for raw, decoded in zip(row['channels'][ch]['raw_timestamp_seconds'][-2:],
                    [row['channels'][ch]['decoded_relative_items'][-1]['start_time'],
                     row['channels'][ch]['decoded_relative_items'][-1]['end_time']]))
                for ch in ('near_left', 'near_right')],
            'end_only_replacement_would_be_invalid_for_some_ctc_start': any(max(ends) <= w[-1]['start'] for w in old_words),
            'status': 'followup_candidate_only_no_annotation_changed'})
    summary['terminal_followup_candidates'] = len(terminal_candidates)
    selection = Path('.scratch/chime6_alignment_20261109/word_boundary_sample_20261110_v2')
    refs = json.loads((selection/'active_review.private.json').read_text())['rows']
    qwen_refs = {r['case_id']: r for r in json.loads((out/'review_alignments.private.json').read_text())}
    auto_refs = {r['case_id']: r for r in json.loads(Path('.scratch/chime6_alignment_20261109/pilot/alignment_proposals.private.json').read_text())['rows']}
    ref_rows, old_all, new_all, old_edited, new_edited = [], [], [], [], []
    counts = Counter()
    for ref in refs:
        a = auto_refs[ref['case_id']]['words']; b = qwen_refs[ref['case_id']]['alignment']['words']
        if len(b) != len(ref['words']):
            counts['missing_qwen_reference_words'] += len(ref['words']); continue
        for i, (original, proposed, reference) in enumerate(zip(a, b, ref['words'])):
            if [original['word'], proposed['word']] != [reference['word']]*2:
                raise ValueError('Provisional review tokens differ')
            touched = boundary_difference(original, reference) > .000051
            counts['all_reference_words'] += 1
            if ref['status'] != 'reviewed_draft':
                counts['unjudgeable_reference_words_excluded_from_deviation'] += 1; continue
            counts['reviewed_draft_words'] += 1
            counts['reviewed_draft_manually_edited_words'] += touched
            if not (valid(original) and valid(proposed) and valid(reference)):
                counts['invalid_qwen_or_reference_intervals'] += 1; continue
            old_diff, new_diff = boundary_difference(original, reference), boundary_difference(proposed, reference)
            old_all.append(old_diff); new_all.append(new_diff)
            if touched: old_edited.append(old_diff); new_edited.append(new_diff)
            ref_rows.append({'case_id': ref['case_id'], 'word_index': i, 'word': reference['word'],
                             'manually_edited': touched, 'ctc_reference_difference': old_diff,
                             'qwen_reference_difference': new_diff})
    summary['provisional_user_reference'] = {'warning': 'Edited CTC proposals are not independent gold. No accuracy ranking follows.',
        'counts': dict(counts), 'common_valid_reviewed_words': len(old_all),
        'all_reviewed': {'ctc': summarize_deviation(old_all), 'qwen': summarize_deviation(new_all)},
        'common_valid_manually_edited_words': len(old_edited),
        'manually_edited_only': {'ctc': summarize_deviation(old_edited), 'qwen': summarize_deviation(new_edited)}}
    summary['flagged_channel_word_records'] = len(flagged)
    summary['flagged_unique_words'] = len({(r['case_id'], r['word_index']) for r in flagged})
    repair_audit = {name: {key: stats[key] for key in ('raw_zero_intervals', 'raw_reversed_intervals',
                    'decoded_zero_intervals', 'new_zero_intervals_after_native_repair')}
                    for name, stats in summary['channels'].items()}
    for filename, value in [('summary.json', summary), ('flagged_boundaries.private.json', flagged),
                            ('paired_channels.private.json', paired), ('review_deviations.private.json', ref_rows),
                            ('terminal_candidates.private.json', terminal_candidates),
                            ('timestamp_repair_audit.private.json', repair_audit)]:
        (out/filename).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
