"""Mechanical integrity for both partitions; model diagnostics on public only."""
from collections import Counter
from pathlib import Path

from notsofar_expand import ROOT, get_plan
from prepare_notsofar_pilot import pcm
from hard_tiers import tier
from score_predictions import read_jsonl, evaluate
from run_chime_soft_end_comparison import read, save, sha


def verify_conditions(data, folder):
    rows = read_jsonl(data/'inputs.jsonl'); by_id = {r['clip_id']: r for r in rows}
    labels = read_jsonl(data/'labels.jsonl'); truth = {r['clip_id']: r for r in labels}
    if set(by_id) != set(truth): raise ValueError('Labels/inputs disagree')
    manifest = read(data/'dataset_manifest.json')
    if manifest['inputs_sha256'] != sha(data/'inputs.jsonl') or manifest['labels_sha256'] != sha(data/'labels.jsonl'): raise ValueError('Dataset changed')
    references = {}
    for row in rows:
        if {s['segment_id'] for s in row['segments']} != {u['segment_id'] for u in truth[row['clip_id']]['utterances']}: raise ValueError('Target IDs disagree')
        if sha(data/row['audio']) != row['audio_sha256']: raise ValueError('Audio changed')
        for speaker, refs in row['registered_speakers'].items():
            for reference in refs:
                if sha(data/reference['path']) != reference['sha256']: raise ValueError('Reference changed')
                references[reference['path']] = pcm(data/reference['path'])
        for target in row['segments']:
            if not 0 <= target['start'] < target['end'] <= len(pcm(data/row['audio']))/32000: raise ValueError('Invalid target')
            if 'speaker' in target or 'text' in target: raise ValueError('Target answer leakage')
    # Do not put unused references from the other partition in this dataset folder.
    if {p.relative_to(data).as_posix() for p in (data/'references').glob('*.wav')} != set(references): raise ValueError('Unregistered reference file')
    variants = read_jsonl(folder/'condition_inputs.jsonl'); seen = set()
    reference_checks = target_checks = 0
    for variant in variants:
        key = variant['condition'], variant['clip_id']
        if key in seen: raise ValueError('Duplicate condition')
        seen.add(key); row = by_id[variant['clip_id']]
        path = folder/variant['audio']
        if sha(path) != variant['input_wav_sha256']: raise ValueError('Condition WAV changed')
        raw = pcm(path); offset = variant['conversation_offset_seconds']
        if raw[round(offset*16000)*2:] != pcm(data/row['audio']): raise ValueError('Conversation PCM changed')
        pad = 0 if variant['condition'].endswith('_rev') else int(variant['condition'][3:7])/1000
        if any(raw[:round(pad*32000)]): raise ValueError('Nonzero padding')
        expected_order = sorted(row['registered_speakers'], reverse=variant['condition'].endswith('_rev'))
        expected = [(s, r) for s in expected_order for r in row['registered_speakers'][s]]
        if len(expected) != len(variant['enrollment_intervals']): raise ValueError('Reference count differs')
        for item, (speaker, reference) in zip(variant['enrollment_intervals'], expected):
            first, last = round(item['start']*16000), round(item['end']*16000)
            if item['speaker'] != speaker or raw[first*2:last*2] != references[reference['path']]: raise ValueError('Reference identity/PCM changed')
            reference_checks += 1
        if [t['segment_id'] for t in variant['targets']] != [t['segment_id'] for t in row['segments']]: raise ValueError('Short target lost')
        for target, original in zip(variant['targets'], row['segments']):
            if max(abs(target[k]-offset-original[k]) for k in ('start', 'end')) > 1e-7: raise ValueError('Wrong target shift')
            target_checks += 1
    from evaluate_submission import CONDITIONS
    if seen != {(condition, cid) for condition in CONDITIONS for cid in by_id}: raise ValueError('Missing condition')
    return {'clips': len(rows), 'seconds': sum(len(pcm(data/r['audio']))/32000 for r in rows),
        'main_candidates': sum(u['score_eligible'] for r in labels for u in r['utterances']),
        'hard_candidates': sum(tier(u) is not None for r in labels for u in r['utterances']),
        'short_hard': sum(tier(u) in ('short_clean', 'short_overlap') for r in labels for u in r['utterances']),
        'conditions': len(variants), 'conversation_pcm_checks': len(variants),
        'reference_pcm_checks': reference_checks, 'target_shift_checks': target_checks}


def main():
    plan = get_plan(); summary = {'version': plan['version'], 'official_dataset_adopted': False, 'partitions': {}}
    people = {split: {s for w in plan['windows'] if w['split'] == split for s in w['speakers']} for split in ('public_candidate', 'private_candidate')}
    if set.intersection(*people.values()): raise ValueError('Partition identity overlap')
    if {w['meeting_id'] for w in plan['windows']} & set(plan['enrollment_meetings_reserved_whole']): raise ValueError('Enrollment meeting scored')
    paths = [ROOT/'plan.private.json', ROOT/'audio_manifest.private.json']
    for split in people:
        data, conditions = ROOT/'prepared'/split, ROOT/'conditions'/split
        summary['partitions'][split] = verify_conditions(data, conditions)
        summary['partitions'][split]['unique_speakers'] = len(people[split])
        refs = read(data/'enrollment_manifest.private.json')
        if set(refs) != people[split]: raise ValueError('Cross-partition enrollment leakage')
        paths.extend(data/name for name in ('inputs.jsonl', 'labels.jsonl', 'enrollment_manifest.private.json', 'dataset_manifest.json'))
        paths.extend(conditions/name for name in ('plan.json', 'condition_inputs.jsonl'))
    public = ROOT/'prepared/public_candidate'; run = ROOT/'public_wespeaker_run'
    runtime = read(run/'run_manifest.json')
    if runtime['inputs_sha256'] != sha(public/'inputs.jsonl') or runtime['transcripts_or_labels_read']: raise ValueError('Baseline scope mismatch')
    truth, preds = read_jsonl(public/'labels.jsonl'), read_jsonl(run/'predictions.jsonl')
    main_result = evaluate(truth, preds)
    mapping = {(r['clip_id'], p['segment_id']): p['speaker'] for r in preds for p in r['predictions']}
    hard = [(mapping[(r['clip_id'], u['segment_id'])] == u['speaker'], tier(u)) for r in truth for u in r['utterances'] if tier(u)]
    summary['public_baseline_single_input'] = {'main_correct': sum(d['correct'] for d in main_result['details']),
        'main_total': len(main_result['details']), 'hard_correct': sum(v for v, _ in hard), 'hard_total': len(hard),
        'invariance_measured': False, 'official_score': False}
    if list(ROOT.glob('private*run*/predictions.jsonl')): raise ValueError('Unexpected private inference output')
    save(ROOT/'model_execution_scope.json', {'public_model_input_sha256': runtime['inputs_sha256'],
        'private_model_inference_in_this_phase': False, 'private_results_used_for_selection_or_tuning': False})
    summary['private_model_inference_in_this_phase'] = False
    save(ROOT/'validation_summary.json', summary)
    paths += [run/'run_manifest.json', run/'predictions.jsonl', run/'embeddings.npz', ROOT/'model_execution_scope.json', ROOT/'validation_summary.json']
    paths += [Path('speaker_project')/name for name in ('notsofar_expand.py', 'notsofar_pilot.py',
        'prepare_notsofar_pilot.py', 'make_pilot_condition_inputs.py', 'validate_notsofar_expanded.py', 'test_notsofar_pilot.py')]
    save(ROOT/'verification_manifest.json', {'files': {str(p): sha(p) for p in paths}})
    print(__import__('json').dumps(summary, indent=2))


if __name__ == '__main__': main()
