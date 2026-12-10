"""Session/word paired diagnostics, context completeness and quality gate."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from chime_expanded_validation import ROOT, inputs
from chime_expanded_context import target_sensitivity
from run_chime_soft_end_comparison import read, save, sha, boundary_difference


def group_summary(rows, ctc, qwen):
    pairs, invalid, terminal_pairs = [], [], []
    moved, eligible, all_valid, checks_agree = 0, 0, 0, 0
    tail_before, tail_qwen, tail_denominator = 0, 0, 0
    for row in rows:
        a, b = ctc[row['case_id']], qwen[row['case_id']]
        words, qwords = a['baseline_words'], b['words']
        boundary_difference(words, qwords)
        valid = [w['valid_interval'] for w in qwords]
        differences = boundary_difference(words, qwords)
        pairs.extend(d for d, ok in zip(differences, valid) if ok)
        invalid.extend(flag for w in qwords for flag in w['flags'])
        all_valid += all(valid)
        checks_agree += all(valid) and max(differences, default=0) <= .100001
        if valid[-1]:
            terminal_pairs.append(abs(words[-1]['end']-qwords[-1]['end']))
            if row['related_falign_end_proxy'] is not None:
                tail_denominator += 1
                tail_before += words[-1]['end']-row['related_falign_end_proxy'] > .100001
                tail_qwen += qwords[-1]['end']-row['related_falign_end_proxy'] > .100001
        if a['soft_eligible']:
            eligible += 1
            moved += abs(a['soft_alignment']['words'][-1]['end']-words[-1]['end']) > 1e-6
    return {'utterances': len(rows), 'speakers': len({r['speaker'] for r in rows}),
        'words': sum(len(r['canonical_words']) for r in rows),
        'qwen_invalid_flags': dict(Counter(invalid)),
        'qwen_unique_invalid_words': sum(not w['valid_interval'] for r in rows for w in qwen[r['case_id']]['words']),
        'qwen_zero_duration_words': sum(w['end'] == w['start'] for r in rows for w in qwen[r['case_id']]['words']),
        'qwen_all_words_valid_utterances': int(all_valid),
        'common_valid_words': len(pairs), 'common_max_boundary_difference_over_100ms': int(sum(d > .100001 for d in pairs)),
        'common_max_boundary_difference_over_200ms': int(sum(d > .200001 for d in pairs)),
        'common_max_boundary_difference_median_seconds': float(np.median(pairs)) if pairs else None,
        'valid_terminal_pairs': len(terminal_pairs), 'terminal_end_difference_over_200ms': int(sum(d > .200001 for d in terminal_pairs)),
        'proxy_terminal_common_utterances': tail_denominator,
        'proxy_tail_over_100ms_ctc': int(tail_before), 'proxy_tail_over_100ms_qwen': int(tail_qwen),
        'single_channel_soft_eligible': eligible, 'soft_terminal_moved': int(moved),
        'all_words_valid_and_model_difference_within_100ms_utterances': int(checks_agree),
        'accepted_gold_utterances': 0}


def main():
    plan, _ = inputs()
    crows, qrows = read(ROOT/'ctc.private.json'), read(ROOT/'qwen.private.json')
    ctc = {r['case_id']: r for r in crows}; qwen = {r['case_id']: r['alignment'] for r in qrows}
    expected = {r['case_id'] for r in plan['rows']}
    if set(ctc) != expected or set(qwen) != expected or len(crows) != len(expected) or len(qrows) != len(expected):
        raise ValueError('Incomplete or duplicate target results')
    for name in ('ctc_metadata.json', 'qwen_metadata.json'):
        if read(ROOT/name)['plan_sha256'] != sha(ROOT/'plan.private.json'): raise ValueError('Runtime plan differs')
    if expected.intersection(plan['excluded_case_ids']): raise ValueError('Calibration utterance reused')
    if any(r['speaker'] in plan['excluded_speakers'] for r in plan['rows']): raise ValueError('Excluded speaker reused')
    summary = {'version': plan['version'], 'all_outputs_provisional': True,
        'official_hard_count': None, 'official_scores_modified': False,
        'total': group_summary(plan['rows'], ctc, qwen),
        'sessions': {s: group_summary([r for r in plan['rows'] if r['session'] == s], ctc, qwen)
                     for s in sorted(plan['audio'])}}
    review_packet = []
    for row in plan['rows']:
        a, b = ctc[row['case_id']], qwen[row['case_id']]
        for words in [a['baseline_words']]+([a['soft_alignment']['words']] if a['soft_eligible'] else []):
            boundary_difference(words, [{'word': w, 'start': 0, 'end': 0} for w in row['canonical_words']])
            if any(w['end'] <= w['start'] or not np.isfinite(w['start']+w['end'])
                   or w['start'] < row['native_start']-.3-1e-6 or w['end'] > row['native_end']+.3+1e-6 for w in words):
                raise ValueError('Invalid CTC word bounds')
            if any(right['start'] < left['end']-1e-6 for left, right in zip(words, words[1:])): raise ValueError('CTC word order')
        if a['soft_eligible'] and a['soft_alignment']['acoustic_log_score_loss'] > 4.0001: raise ValueError('Unbounded loss')
        diff = boundary_difference(a['baseline_words'], b['words'])
        valid = all(w['valid_interval'] for w in b['words'])
        reason = 'invalid_auxiliary_intervals' if not valid else ('model_disagreement' if max(diff) > .100001 else 'checks_agree_still_unverified')
        review_packet.append({**row, 'ctc': a, 'qwen': b, 'review_reason': reason,
                              'automatic_acceptance': False, 'additional_user_listening_requested': False})
    summary['review_reasons'] = dict(Counter(r['review_reason'] for r in review_packet))
    save(ROOT/'review_packet.private.json', review_packet)
    context_plan = read(ROOT/'context_plan_v3.private.json')
    context_rows = read(ROOT/'context_alignments_v3.private.json')
    context = {r['case_id']: r for r in context_rows}
    if set(context) != {r['case_id'] for r in context_plan['rows']} or len(context) != len(context_rows): raise ValueError('Context incomplete')
    if context_plan['target_plan_sha256'] != sha(ROOT/'plan.private.json'): raise ValueError('Context target plan differs')
    for planned in context_plan['rows']:
        if any(context[planned['case_id']][key] != value for key, value in planned.items()):
            raise ValueError('Context source identity differs')
    for path, expected_hash in context_plan['overlay_sha256'].items():
        if sha(Path(path)) != expected_hash: raise ValueError('User review modified')
    sensitivities = []
    for row in plan['rows']:
        others = [context[i] for i in context_plan['target_context'][row['case_id']]]
        if any(r['speaker'] == row['speaker'] for r in others): raise ValueError('Own speech counted as other')
        alternate = deepcopy(others)
        for other in alternate:
            replacement = ctc.get(other['case_id'])
            # Preserve user review overlays; only substitute newly generated proposals.
            if replacement and replacement['soft_eligible'] and other['source'] != 'preserved_user_review':
                other['words'] = replacement['soft_alignment']['words']
        bands = {str(delta): target_sensitivity(row, others, delta) for delta in (.025, .05, .1)}
        baseline = target_sensitivity(row, others, 0)
        alternative = target_sensitivity(row, alternate, 0)
        sensitivities.append({'case_id': row['case_id'], 'baseline': baseline, 'soft_context_alternative': alternative,
                              'conditional_bands': bands, 'accepted_gold': False})
    summary['context'] = {'unique_utterances': len(context), 'word_proposals': sum(len(r['words']) for r in context_rows),
        'sources': dict(Counter(r['source'] for r in context_rows)),
        'unresolved_utterances': sum(r['unresolved'] for r in context_rows),
        'targets_with_unresolved_other_speech': sum(r['baseline']['unresolved_other_speech_fraction'] > 1e-8 for r in sensitivities),
        'targets_with_unresolved_context_candidates': sum(r['baseline']['unresolved_context_candidates'] > 0 for r in sensitivities),
        'targets_with_unresolved_potential_input_support': sum(r['baseline']['unresolved_potential_input_support_fraction'] > 1e-8 for r in sensitivities),
        'draft_tier_changes_with_soft_context': sum(r['baseline']['draft_tier'] != r['soft_context_alternative']['draft_tier'] for r in sensitivities),
        'conditional_sensitivity': {str(d): {'targets': len(sensitivities),
             'tier_sensitive': sum(r['conditional_bands'][str(d)]['tier_sensitive'] for r in sensitivities),
             'hard_membership_sensitive': sum(r['conditional_bands'][str(d)]['hard_membership_sensitive'] for r in sensitivities)} for d in (.025, .05, .1)}}
    save(ROOT/'hard_sensitivity.private.json', {'warning': 'Scenarios on provisional context, not validated error bounds or official Hard counts', 'rows': sensitivities})
    summary['quality_gate'] = {'status': 'not_ready_for_official_word_gold_or_hard',
        'reason': 'Unreviewed context and widespread invalid or disagreeing auxiliary boundaries; model agreement is not correctness',
        'automatic_accepted': 0, 'requires_new_user_review_now': False}
    save(ROOT/'summary.json', summary)
    paths = [ROOT/name for name in ('plan.private.json', 'ctc.private.json', 'qwen.private.json', 'ctc_metadata.json',
         'qwen_metadata.json', 'context_plan_v3.private.json', 'context_alignments_v3.private.json', 'context_audio_extension.json',
         'review_packet.private.json', 'hard_sensitivity.private.json', 'summary.json')]
    paths += [Path('speaker_project')/name for name in ('chime_expanded_validation.py', 'chime_expanded_context.py',
                                                      'analyze_chime_expanded_validation.py', 'test_chime_expanded_validation.py', 'extend_chime_cached_context.py')]
    save(ROOT/'verification_manifest.json', {'files': {str(p): sha(p) for p in paths},
        'checks': ['source/audio/model hashes', 'frozen plans and complete targets/context', 'excluded calibration targets/speaker',
                   'reference words/order/bounds', 'bounded acoustic loss', 'preserved review overlays', 'time union and explicit unresolved speech']})
    print(__import__('json').dumps(summary, indent=2))


if __name__ == '__main__': main()
