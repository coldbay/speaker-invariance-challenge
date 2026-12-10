"""Read-only attribution audit; diagnostics never replace submitted predictions.

Coverage categories describe emitted intervals, not audible speech or ASR truth.
An independent interval-union projection checks the legacy sum projection.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from diarization_projection import map_enrollment, project_predictions
from evaluation_io import read, read_jsonl, save, sha, pcm
from hard_tiers import tier
from notsofar_asr_reference import normalizer


def intersection(a, b, c, d):
    return max(0., min(b, d) - max(a, c))


def union_length(intervals):
    total = 0.; last = None
    for a, b in sorted((a, b) for a, b in intervals if b > a):
        if last is None or a > last:
            total += b-a
        elif b > last:
            total += b-last
        last = b if last is None else max(last, b)
    return total


def coverage_audit(segments, mapping, target, offset):
    left, right = target['start']+offset, target['end']+offset
    anonymous = defaultdict(list); registered = defaultdict(list)
    for segment in segments:
        a, b = max(left, segment['start']), min(right, segment['end'])
        if b <= a: continue
        speaker = str(segment['speaker'])
        anonymous[speaker].append((a, b))
        if speaker in mapping: registered[mapping[speaker]].append((a, b))
    summed = {k: sum(b-a for a, b in v) for k, v in registered.items()}
    united = {k: union_length(v) for k, v in registered.items()}
    def select(coverage):
        ranked = sorted(coverage, key=lambda k: (-coverage[k], k))
        if len(ranked) > 1 and abs(coverage[ranked[0]]-coverage[ranked[1]]) < 1e-9: return None
        return ranked[0] if ranked else None
    prediction = select(summed)
    category = ('equal_registered_coverage_tie' if registered else
                'only_unmapped_anonymous_coverage' if anonymous else 'no_emitted_segment_at_target_time')
    nearest_gap = min((max(left-s['end'], s['start']-right, 0.) for s in segments), default=None)
    return {'independent_sum_prediction': prediction, 'independent_union_prediction': select(united),
            'missing_category': category if prediction is None else None,
            'anonymous_coverage_seconds': {k: union_length(v) for k, v in anonymous.items()},
            'registered_union_seconds': united,
            'duplicate_registered_seconds': sum(summed[k]-united[k] for k in summed),
            'nearest_emitted_interval_gap_seconds': nearest_gap}


def contiguous_tokens(needle, haystack):
    return bool(needle) and any(haystack[i:i+len(needle)] == needle for i in range(len(haystack)-len(needle)+1))


def text_evidence(target, segments, offset, normalize):
    tokens = normalize(target['text']).split()
    left, right = target['start']+offset, target['end']+offset
    # A match proves emitted words exist locally, not a forced word alignment.
    found = [s for s in segments if contiguous_tokens(tokens, normalize(s['text']).split())]
    at_time = [s for s in found if intersection(left, right, s['start'], s['end']) > 0]
    near = [s for s in found if max(left-s['end'], s['start']-right, 0.) <= 1.]
    status = ('empty_after_normalization' if not tokens else 'exact_tokens_in_overlapping_segment' if at_time else
              'exact_tokens_only_within_one_second' if near else 'exact_tokens_elsewhere_only' if found else 'no_exact_token_sequence')
    return {'status': status, 'normalized_target': ' '.join(tokens), 'matching_segment_speakers': [str(s['speaker']) for s in at_time],
            'target_token_count': len(tokens)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.scratch/notsofar_expanded_20261110'))
    p.add_argument('--run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); root = args.root
    run = args.run if args.run is not None else root/'colab_public_gpu_fp16_20261110'
    data = root/'prepared/public_candidate'
    if args.output.exists(): raise FileExistsError('Keep earlier audits immutable')
    plan = read(run/'plan.json'); truth = {r['clip_id']: r for r in read_jsonl(data/'labels.jsonl')}
    inputs = {r['clip_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    if any(r['split'] != 'public_candidate' for r in inputs.values()): raise ValueError('Public audit only')
    audio_seconds = {cid: len(pcm(data/row['audio']))/32000 for cid,row in inputs.items()}
    conditions = {(r['condition'], r['clip_id']): r for r in read_jsonl(root/'conditions/public_candidate/condition_inputs.jsonl')}
    norm = normalizer(); counts = Counter(); missing = Counter(); errors = Counter(); text = defaultdict(Counter)
    unmapped_ids = Counter(); per_group = defaultdict(Counter); details = []; jobs = []; example_buckets = defaultdict(list)
    paths = [data/'inputs.jsonl', data/'labels.jsonl', run/'plan.json', run/'candidate_scores.json', Path(__file__)]
    for job in plan['jobs']:
        cid, condition = job['clip_id'], job['condition']; path = run/'jobs'/condition/f'{cid}.json'
        paths.append(path); raw = read(path); offset = raw['conversation_offset_seconds']; variant = conditions[(condition, cid)]
        if raw['plan_sha256'] != sha(run/'plan.json'): raise ValueError('Mixed source run')
        mapping, _ = map_enrollment(raw['segments'], variant['enrollment_intervals'])
        if mapping != raw['speaker_mapping']: raise ValueError('Enrollment mapping is not reproducible')
        predicted = project_predictions(raw['segments'], mapping, inputs[cid]['segments'], offset)
        if predicted != raw['predictions']: raise ValueError('Projection is not reproducible')
        by_id = {r['segment_id']: r for r in raw['predictions']}
        conversation_ids = {str(s['speaker']) for s in raw['segments'] if intersection(offset, offset+audio_seconds[cid], s['start'], s['end']) > 0}
        for speaker in conversation_ids-set(mapping):
            has_enrollment = any(intersection(s['start'], s['end'], r['start'], r['end']) > 0
                for s in raw['segments'] if str(s['speaker']) == speaker for r in variant['enrollment_intervals'])
            unmapped_ids['overlaps_enrollment_but_unselected' if has_enrollment else 'never_overlaps_enrollment'] += 1
        jobs.append({**job, 'conversation_anonymous_ids': sorted(conversation_ids), 'enrollment_mapping': mapping,
                     'unmapped_conversation_ids': sorted(conversation_ids-set(mapping))})
        for target in truth[cid]['utterances']:
            record = by_id[target['segment_id']]; audit = coverage_audit(raw['segments'], mapping, target, offset)
            if record['speaker'] != audit['independent_sum_prediction']: raise ValueError('Independent sum projection differs')
            counts['target_condition_predictions'] += 1
            group = 'main' if target['score_eligible'] else tier(target)
            correct = record['speaker'] == target['speaker']; per_group[group]['predictions'] += 1
            per_group[group]['correct'] += correct
            counts['independent_union_prediction_changes'] += audit['independent_union_prediction'] != record['speaker']
            counts['targets_with_duplicate_registered_intervals'] += audit['duplicate_registered_seconds'] > 1e-8
            evidence = text_evidence(target, raw['segments'], offset, norm)
            if correct: category = 'correct'
            elif record['speaker'] is None:
                category = audit['missing_category']; missing[category] += 1; per_group[group]['missing'] += 1
            else:
                category = ('wrong_with_truth_registered_coverage' if audit['registered_union_seconds'].get(target['speaker'], 0) > 0
                            else 'wrong_without_truth_registered_coverage')
                errors[category] += 1
            text[category][evidence['status']] += 1
            if evidence['status'] == 'exact_tokens_in_overlapping_segment':
                matched = evidence['matching_segment_speakers']
                counts['exact_text_local_single_anonymous_id'] += len(set(matched)) == 1
            if category != 'correct': per_group[group][category] += 1
            item = {'clip_id': cid, 'condition': condition, 'segment_id': target['segment_id'], 'group': group,
                    'truth_speaker': target['speaker'], 'prediction': record['speaker'], 'correct': correct,
                    'text': target['text'], 'start': target['start'], 'end': target['end'], 'category': category,
                    'geometry': audit, 'text_evidence': evidence}
            details.append(item)
            if not correct and len(example_buckets[category]) < 3:
                example_buckets[category].append({**item, 'nearby_emitted_segments': [s for s in raw['segments']
                    if s['end'] >= target['start']+offset-1 and s['start'] <= target['end']+offset+1]})
    missing_targets = {(r['clip_id'], r['segment_id']) for r in details if r['prediction'] is None}
    missing_patterns = Counter()
    for key in missing_targets:
        rows = [r for r in details if (r['clip_id'], r['segment_id']) == key]
        missing_patterns['all_conditions_missing' if all(r['prediction'] is None for r in rows) else 'some_conditions_missing'] += 1
    for group, values in per_group.items():
        accounted = values['correct']+values['missing']+values['wrong_with_truth_registered_coverage']+values['wrong_without_truth_registered_coverage']
        if accounted != values['predictions']: raise ValueError('Outcome categories do not partition predictions: '+group)
    baseline = read(run/'candidate_scores.json')['invariance']
    if per_group['main']['correct'] != sum(v['correct'] for v in baseline['main']['per_condition'].values()):
        raise ValueError('Main totals differ from existing scorer')
    if sum(v['correct'] for k,v in per_group.items() if k != 'main') != baseline['hard']['all']['correct_runs']:
        raise ValueError('Hard totals differ from existing scorer')
    summary = {'version': 'notsofar-emission-coverage-audit-v2', 'official_score': False,
        'counts': dict(counts), 'missing_predictions': dict(missing), 'nonmissing_errors': dict(errors),
        'unmapped_anonymous_id_job_instances': dict(unmapped_ids), 'missing_unique_targets': len(missing_targets),
        'missing_patterns_unique_targets': dict(missing_patterns), 'per_group': dict(per_group),
        'text_evidence_by_category': {k: dict(v) for k, v in text.items()},
        'jobs_with_unmapped_conversation_ids': sum(bool(j['unmapped_conversation_ids']) for j in jobs),
        'conclusions_scope': ['Coverage geometry is reproducible; no audio/transcript gold changes.',
            'Unmapped anonymous IDs can coexist with all four enrollment IDs being mapped.',
            'No exact sequence is not proof of ASR omission; paraphrases, normalization and overlap can differ.',
            'Local exact text is segment-level evidence, not validated word alignment or correct speaker assignment.'],
        'source_sha256': {str(p): sha(p) for p in paths}}
    args.output.mkdir(parents=True)
    save(args.output/'summary.json', summary); save(args.output/'predictions.private.json', details)
    save(args.output/'examples.private.json', dict(example_buckets)); save(args.output/'anonymous_ids.private.json', jobs)
    print(__import__('json').dumps({k:v for k,v in summary.items() if k not in ('source_sha256','conclusions_scope')}, indent=2))


if __name__ == '__main__': main()
