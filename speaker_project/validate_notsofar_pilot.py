"""Validate actual PCM preservation, boundaries and a single-input baseline."""
from collections import Counter
from pathlib import Path

import numpy as np

from notsofar_pilot import ROOT, SOURCES, verified_plan
from prepare_notsofar_pilot import DATA, pcm
from hard_tiers import tier
from score_predictions import read_jsonl, evaluate
from run_chime_soft_end_comparison import read, save, sha


def main():
    plan = verified_plan()
    inputs = read_jsonl(DATA/'inputs.jsonl'); labels = read_jsonl(DATA/'labels.jsonl')
    by_id = {r['clip_id']: r for r in inputs}; truth = {r['clip_id']: r for r in labels}
    if set(by_id) != set(truth): raise ValueError('Input/label clips differ')
    manifest = read(DATA/'dataset_manifest.json')
    if manifest['inputs_sha256'] != sha(DATA/'inputs.jsonl') or manifest['labels_sha256'] != sha(DATA/'labels.jsonl'): raise ValueError('Dataset changed')
    for row in inputs:
        if sha(DATA/row['audio']) != row['audio_sha256']: raise ValueError('Clip changed')
        if {s['segment_id'] for s in row['segments']} != {s['segment_id'] for s in truth[row['clip_id']]['utterances']}: raise ValueError('Targets/labels differ')
        for s in row['segments']:
            if not 0 <= s['start'] < s['end'] <= len(pcm(DATA/row['audio']))/32000: raise ValueError('Target outside clip')
    folder = ROOT/'condition_inputs_all_targets'
    variants = read_jsonl(folder/'condition_inputs.jsonl')
    if len(variants) != 10*len(inputs): raise ValueError('Missing conditions')
    conditions = set(); checked_refs = 0; checked_targets = 0
    for variant in variants:
        key = variant['condition'], variant['clip_id']
        if key in conditions: raise ValueError('Duplicate condition')
        conditions.add(key)
        row = by_id[variant['clip_id']]; raw = pcm(folder/variant['audio'])
        if sha(folder/variant['audio']) != variant['input_wav_sha256']: raise ValueError('Packed WAV changed')
        offset = variant['conversation_offset_seconds']; prefix = round(offset*16000)*2
        if raw[prefix:] != pcm(DATA/row['audio']): raise ValueError('Conversation PCM altered')
        if [s['segment_id'] for s in variant['targets']] != [s['segment_id'] for s in row['segments']]: raise ValueError('Short target lost')
        pad = 0 if variant['condition'].endswith('_rev') else int(variant['condition'][3:7])/1000
        if any(raw[:round(pad*32000)]): raise ValueError('Leading padding is not silence')
        expected_order = sorted(row['registered_speakers'], reverse=variant['condition'].endswith('_rev'))
        expected = [(speaker, reference) for speaker in expected_order for reference in row['registered_speakers'][speaker]]
        if len(expected) != len(variant['enrollment_intervals']): raise ValueError('Reference count changed')
        for interval, (speaker, reference) in zip(variant['enrollment_intervals'], expected):
            if interval['speaker'] != speaker: raise ValueError('Registered identity changed with order')
            first, last = round(interval['start']*16000), round(interval['end']*16000)
            if raw[first*2:last*2] != pcm(DATA/reference['path']): raise ValueError('Reference PCM altered')
            checked_refs += 1
        for a, b in zip(variant['targets'], row['segments']):
            if max(abs(a[k]-offset-b[k]) for k in ('start', 'end')) > 1e-7: raise ValueError('Wrong target time shift')
            checked_targets += 1
    preds = read_jsonl(ROOT/'wespeaker_run/predictions.jsonl')
    main_result = evaluate(labels, preds)
    predicted = {(r['clip_id'], p['segment_id']): p['speaker'] for r in preds for p in r['predictions']}
    hard = [(u['speaker'] == predicted[(r['clip_id'], u['segment_id'])], tier(u)) for r in labels for u in r['utterances'] if tier(u)]
    refs = read(DATA/'enrollment_manifest.private.json'); embeddings = np.load(ROOT/'wespeaker_run/embeddings.npz')
    reference_checks = []
    for person, references in refs.items():
        pair = [embeddings['reference/'+r['path']] for r in references]
        other = [embeddings['reference/'+r['path']] for p, rr in refs.items() if p != person for r in rr]
        for direction, (a, b) in enumerate((pair, pair[::-1])):
            same, maximum_other = float(a@b), max(float(a@o) for o in other)
            reference_checks.append({'speaker': person, 'direction': direction, 'same_pair_cosine': same,
                'max_other_cosine': maximum_other, 'same_pair_rank1': same > maximum_other})
    save(ROOT/'reference_embedding_checks.private.json', reference_checks)
    # No repeated inference is fabricated: these are the original-input results only.
    summary = {'dataset': manifest, 'condition_files': len(variants), 'conversation_pcm_checks': len(variants),
        'reference_pcm_checks': checked_refs, 'target_shift_checks': checked_targets,
        'short_hard_utterances_retained': sum(tier(u) in ('short_clean', 'short_overlap') for r in labels for u in r['utterances']),
        'baseline_single_input': {'main_correct': sum(d['correct'] for d in main_result['details']), 'main_total': len(main_result['details']),
            'hard_correct': sum(v for v, _ in hard), 'hard_total': len(hard), 'inference_conditions': 1,
            'hard_tiers': {g: {'correct': sum(v for v, t in hard if t == g), 'total': sum(t == g for _, t in hard)} for g in sorted({t for _, t in hard})},
            'official_leaderboard': False, 'invariance_measured': False},
        'reference_pair_rank1_directions': sum(r['same_pair_rank1'] for r in reference_checks),
        'reference_pair_directions': len(reference_checks), 'embedding_agreement_is_human_identity_verification': False,
        'human_audio_verified': False, 'official_dataset_adopted': False}
    save(ROOT/'validation_summary.json', summary)
    paths = [ROOT/'plan.private.json', ROOT/'audio_manifest.private.json', DATA/'inputs.jsonl', DATA/'labels.jsonl',
         DATA/'dataset_manifest.json', DATA/'enrollment_manifest.private.json', folder/'plan.json', folder/'condition_inputs.jsonl',
         ROOT/'wespeaker_run/run_manifest.json', ROOT/'wespeaker_run/predictions.jsonl', ROOT/'wespeaker_run/embeddings.npz', ROOT/'reference_embedding_checks.private.json',
         ROOT/'validation_summary.json']
    paths += [Path('speaker_project')/name for name in ('notsofar_pilot.py', 'prepare_notsofar_pilot.py',
        'make_pilot_condition_inputs.py', 'validate_notsofar_pilot.py', 'notsofar_expansion_catalog.py', 'test_notsofar_pilot.py')]
    paths += [ROOT/'expansion_scenario.private.json']
    save(ROOT/'verification_manifest.json', {'files': {str(p): sha(p) for p in paths}, 'official_scores_modified': False})
    print(__import__('json').dumps(summary, indent=2))


if __name__ == '__main__': main()
