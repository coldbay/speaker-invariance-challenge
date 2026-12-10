"""Operator-only candidate scoring. Partial smoke runs are never invariant scores."""
import argparse
from pathlib import Path

from evaluation_io import read, read_jsonl, save, sha
from hard_tiers import tier
from make_pilot_condition_inputs import jobs
from notsofar_asr_reference import normalizer
from notsofar_asr_metrics import hypothesis_words, word_error_rates, eligibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--asr-reference', type=Path, required=True); args = parser.parse_args()
    inputs, truth = read_jsonl(args.data/'inputs.jsonl'), read_jsonl(args.data/'labels.jsonl')
    if any(r['split'] != 'public_candidate' for r in truth): raise ValueError('Public scoring only in this phase')
    plan = read(args.run/'plan.json')
    if plan['input_sha256'] != sha(args.data/'inputs.jsonl'): raise ValueError('Prediction/input version differs')
    reference = read(args.asr_reference); norm = normalizer(); by_id = {r['clip_id']: r for r in truth}
    completed, per_job = {}, []
    for job in plan['jobs']:
        path = args.run/'jobs'/job['condition']/f"{job['clip_id']}.json"
        if not path.exists(): continue
        raw = read(path)
        if raw['plan_sha256'] != sha(args.run/'plan.json') or not raw['completed']: raise ValueError('Incomplete or mixed-version result')
        cid = job['clip_id']; mapping = {p['segment_id']: p['speaker'] for p in raw['predictions']}
        if len(mapping) != len(raw['predictions']): raise ValueError('Duplicate target prediction')
        utterances = by_id[cid]['utterances']; main = [u for u in utterances if u['score_eligible']]; hard = [u for u in utterances if tier(u)]
        ref = reference['clips'][cid]
        hypothesis = hypothesis_words(raw['segments'], cid, raw['conversation_offset_seconds'], ref, norm)
        rates = word_error_rates(ref['reference'], hypothesis, reference['collar_seconds'])
        per_job.append({'condition': job['condition'], 'clip_id': cid,
            'main_correct': sum(mapping.get(u['segment_id']) == u['speaker'] for u in main), 'main_total': len(main),
            'hard_correct': sum(mapping.get(u['segment_id']) == u['speaker'] for u in hard), 'hard_total': len(hard),
            'missing_predictions': sum(mapping.get(u['segment_id']) is None for u in utterances),
            'asr': rates, 'reached_token_limit': raw['reached_token_limit']})
        completed[(job['condition'], cid)] = raw
    complete = len(completed) == len(plan['jobs'])
    summary = {'version': 'notsofar-public-candidate-scoring-v1', 'data_sha256': sha(args.data/'inputs.jsonl'),
        'run_plan_sha256': sha(args.run/'plan.json'), 'asr_reference_sha256': sha(args.asr_reference),
        'completed_jobs': len(completed), 'planned_jobs': len(plan['jobs']), 'complete': complete,
        'invariance_measured': complete, 'official_score': False, 'per_job': per_job,
        'asr_gate': eligibility(None, None), 'asr_gate_threshold': None}
    if complete:
        from evaluate_submission import score
        table = {(condition, cid): {p['segment_id']: p['speaker'] for p in raw['predictions']}
                 for (condition, cid), raw in completed.items()}
        summary['invariance'] = score(table, truth)
    save(args.run/'candidate_scores.json', summary)
    print(__import__('json').dumps(summary, indent=2))


if __name__ == '__main__': main()
