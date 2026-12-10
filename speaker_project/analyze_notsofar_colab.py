"""Paired public diagnostics for imported MOSS and unchanged legacy methods."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation_io import read, read_jsonl, save, sha
from evaluate_submission import CONDITIONS, score
from hard_tiers import tier
from notsofar_asr_reference import normalizer


def group_counts(table, truth, predicate):
    items = [(r['clip_id'], u) for r in truth for u in r['utterances'] if predicate(u)]
    correct = invariant = flips = same_wrong = missing = 0
    for cid, u in items:
        guesses = [table[(c, cid)].get(u['segment_id']) for c in CONDITIONS]
        right = [g == u['speaker'] for g in guesses]
        correct += sum(right); invariant += all(right); flips += len(set(guesses)) > 1
        same_wrong += len(set(guesses)) == 1 and not all(right); missing += sum(g is None for g in guesses)
    n = len(items)
    return {'utterances': n, 'invariant_correct': invariant, 'invariant_accuracy': invariant/n if n else None,
        'correct_runs': correct, 'runs': n*len(CONDITIONS), 'mean_accuracy': correct/(n*len(CONDITIONS)) if n else None,
        'flipped': flips, 'same_wrong_all_conditions': same_wrong, 'missing_runs': missing}


def paired_invariance(base, alternative, truth, predicate):
    result = Counter()
    for row in truth:
        for u in row['utterances']:
            if not predicate(u): continue
            a = all(base[(c, row['clip_id'])].get(u['segment_id']) == u['speaker'] for c in CONDITIONS)
            b = all(alternative[(c, row['clip_id'])].get(u['segment_id']) == u['speaker'] for c in CONDITIONS)
            result['both_correct' if a and b else 'gained' if b else 'lost' if a else 'neither_correct'] += 1
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--hybrids', type=Path, required=True); parser.add_argument('--wespeaker-run', type=Path, required=True)
    args = parser.parse_args()
    truth = read_jsonl(args.data/'labels.jsonl'); scores = read(args.run/'candidate_scores.json')
    if not scores['complete']: raise ValueError('Need all conditions before invariance analysis')
    plan, receipt = read(args.run/'plan.json'), read(args.run/'import_receipt.json')
    if sha(args.run/'original_results.zip') != receipt['archive_sha256']: raise ValueError('Original ZIP changed')
    hplan = read(args.hybrids/'plan.json')
    if hplan['parent_run_plan_sha256'] != sha(args.run/'plan.json') or hplan['input_sha256'] != sha(args.data/'inputs.jsonl'):
        raise ValueError('Hybrid parent/data differs')
    records = {(r['condition'], r['clip_id']): r for r in read(args.hybrids/'predictions.private.json')}
    if len(records) != len(plan['jobs']): raise ValueError('Incomplete hybrid run')
    tables = {name: {} for name in ['moss', *hplan['methods']]}; raws = {}
    decisions = Counter()
    for job in plan['jobs']:
        key = job['condition'], job['clip_id']; path = args.run/'jobs'/key[0]/f'{key[1]}.json'
        raw = read(path); rec = records[key]; raws[key] = raw
        if rec['parent_raw_sha256'] != sha(path): raise ValueError('Hybrid source changed')
        if rec['emission_sha256'] != hashlib.sha256(json.dumps(raw['segments'], sort_keys=True).encode()).hexdigest():
            raise ValueError('Transcript/timestamp emission changed')
        tables['moss'][key] = {p['segment_id']: p['speaker'] for p in raw['predictions']}
        for method in hplan['methods']:
            tables[method][key] = {p['segment_id']: p['speaker'] for p in rec['predictions'][method]}
        decisions.update(p['decision'] for p in rec['predictions']['moss_relink_verify'])
    reports = {name: score(table, truth) for name, table in tables.items()}
    if reports['moss'] != scores['invariance']: raise ValueError('MOSS scorer mismatch')
    reference_run = read(args.wespeaker_run/'run_manifest.json')
    if reference_run['inputs_sha256'] != sha(args.data/'inputs.jsonl'): raise ValueError('Reference input mismatch')
    original_w = {r['clip_id']: {p['segment_id']: p['speaker'] for p in r['predictions']} for r in read_jsonl(args.wespeaker_run/'predictions.jsonl')}
    w_disagreements = sum(tables['wespeaker_reference'][(c, cid)] != guesses for cid, guesses in original_w.items() for c in CONDITIONS)
    per_clip = {name: {row['clip_id']: {'main': group_counts(table, [row], lambda u: u['score_eligible']),
                                      'hard': group_counts(table, [row], lambda u: tier(u) is not None)} for row in truth}
                for name, table in tables.items()}
    asr = {}
    for metric in ('tcorcwer', 'tcpwer'):
        per_condition = {}
        for condition in CONDITIONS:
            rows = [r['asr'][metric] for r in scores['per_job'] if r['condition'] == condition]
            counts = {k: sum(r[k] for r in rows) for k in ('errors', 'length', 'insertions', 'deletions', 'substitutions')}
            per_condition[condition] = {**counts, 'error_rate': counts['errors']/counts['length']}
        values = [r['error_rate'] for r in per_condition.values()]
        asr[metric] = {'unique_reference_words': per_condition[CONDITIONS[0]]['length'], 'condition_repetitions': len(CONDITIONS),
            'per_condition': per_condition, 'mean_condition_error_rate': float(np.mean(values)),
            'minimum_condition_error_rate': min(values), 'maximum_condition_error_rate': max(values)}
    registration = Counter(); error_context = Counter()
    detail_rows = []
    for row in truth:
        cid = row['clip_id']
        for c in CONDITIONS:
            raw = raws[(c, cid)]; supported = set(raw['speaker_mapping'].values())
            registration['jobs'] += 1; registration['all_four_supported' if len(supported) == 4 else 'incomplete_mapping'] += 1
            for u in row['utterances']:
                guess = tables['moss'][(c, cid)][u['segment_id']]
                if guess != u['speaker']:
                    error_context['errors'] += 1
                    if len(supported) < 4: error_context['errors_with_any_incomplete_mapping'] += 1
                    if u['speaker'] not in supported: error_context['errors_where_truth_id_is_unmapped'] += 1
                    if guess is None: error_context['missing_predictions'] += 1
                    else: error_context['nonmissing_wrong_predictions'] += 1
        for u in row['utterances']:
            guesses = {name: [table[(c, cid)][u['segment_id']] for c in CONDITIONS] for name, table in tables.items()}
            detail_rows.append({'clip_id': cid, **u, 'predictions_by_method': guesses})
    norm = normalizer()
    empty_normalized = {group: sum(not norm(u['text']) for row in truth for u in row['utterances']
                                   if ('main' if u['score_eligible'] else tier(u)) == group)
                        for group in ('main', 'short_clean', 'short_overlap', 'overlap_light', 'overlap_heavy')}
    result = {'version': 'notsofar-colab-frozen-method-comparison-v1', 'official_score': False,
        'data_sha256': sha(args.data/'inputs.jsonl'), 'labels_sha256': sha(args.data/'labels.jsonl'),
        'import_receipt_sha256': sha(args.run/'import_receipt.json'), 'runtime': receipt['runtime'],
        'unique_clips': len(truth), 'unique_speakers': len({u['global_speaker'] for r in truth for u in r['utterances']}),
        'condition_runs': len(raws), 'methods': reports, 'per_clip': per_clip,
        'paired_hard_vs_moss': {name: paired_invariance(tables['moss'], table, truth, lambda u: tier(u) is not None)
                                for name, table in tables.items() if name != 'moss'},
        'asr_from_unchanged_moss_emissions': asr, 'registration': dict(registration),
        'error_cooccurrence_not_causal_attribution': dict(error_context), 'verification_decisions': dict(decisions),
        'targets_with_empty_official_asr_normalization': empty_normalized,
        'wespeaker_reference_vs_prior_single_input_disagreeing_clip_conditions': w_disagreements,
        'asr_gate_threshold': None, 'asr_gate_status': 'not_configured', 'private_inference_performed': False,
        'limitations': [f'{len(truth)} source meetings and {len({u["global_speaker"] for r in truth for u in r["utterances"]})} people; condition repeats are paired diagnostics, not independent samples',
                        'Speaker-only methods preserve emitted text/times; no new ASR-system comparison',
                        'WeSpeaker predictions reuse original utterance embeddings across conditions by design',
                        'Aggregate ASR uses masked full-conversation reference and official filler normalization, not every short target word']}
    output = args.run/'analysis'; output.mkdir(exist_ok=True)
    save(output/'summary.json', result); save(output/'utterance_diagnostics.private.json', detail_rows)
    paths = [output/'summary.json', output/'utterance_diagnostics.private.json', args.run/'import_receipt.json',
             args.run/'candidate_scores.json', args.hybrids/'plan.json', args.hybrids/'predictions.private.json', Path(__file__),
             Path('speaker_project/import_notsofar_results.py'), Path('speaker_project/run_notsofar_frozen_hybrids.py')]
    save(output/'verification_manifest.json', {'files': {str(p): sha(p) for p in paths}})
    for name, report in reports.items():
        print(name, 'Main', report['main']['invariant_correct'], '/', report['main']['utterances'],
              '; Hard', report['hard']['all']['invariant_correct'], '/', report['hard']['all']['utterances'],
              '; Hard flips', report['hard']['all']['flipped'])
    print('ASR tcORC', asr['tcorcwer']['mean_condition_error_rate'], 'range',asr['tcorcwer']['minimum_condition_error_rate'],asr['tcorcwer']['maximum_condition_error_rate'])
    print('Registration',dict(registration),'Error contexts',dict(error_context))


if __name__ == '__main__': main()
