"""Frozen input-context ablation; a change in validity is not timing accuracy."""
import argparse
import inspect
from pathlib import Path

import numpy as np

from chime_expanded_validation import inputs, QROOT, PILOT, ROOT as EXPANDED
from chime_ctc_pilot import normalize_reference
from compare_chime_official_alignment import read_wav
from run_chime_soft_end_comparison import read, save, sha, boundary_difference

ROOT = Path('.scratch/chime6_context_ablation_20261110')
MARGINS = [.3, .15, 0.]


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    old_plan, _ = inputs()
    baseline = {r['case_id']: r['alignment'] for r in read(EXPANDED/'qwen.private.json')}
    rows = [{**r, 'cohort': 'expanded_far', 'baseline_qwen': baseline[r['case_id']]} for r in old_plan['rows']]
    selection = PILOT/'word_boundary_sample_20261110_v2/active_review.private.json'
    reference = read(selection)['rows']
    qreview = {r['case_id']: r['alignment'] for r in read(QROOT/'results_fp32_source/review_alignments.private.json')}
    for row in reference:
        words, _ = normalize_reference(row['reference'])
        rows.append({**row, 'canonical_words': words, 'session': 'S01', 'cohort': 'completed_review_reference',
                     'baseline_qwen': qreview[row['case_id']]})
    sources = [EXPANDED/'plan.private.json', EXPANDED/'qwen.private.json', selection,
               QROOT/'results_fp32_source/review_alignments.private.json']
    plan = {'version': 'qwen-context-ablation-v1', 'sources': {str(p): sha(p) for p in sources},
            'margins_seconds': MARGINS, 'control_seconds': .3, 'rows': rows,
            'model_revision': old_plan['qwen']['revision'], 'precision': 'FP32 CPU source case',
            'parameter_selection': 'Compare original context with half and no extra context before seeing new results; no best-condition selection for gold',
            'official_scores_modified': False, 'automatic_acceptance': False}
    path = ROOT/'plan.private.json'
    if path.exists() and read(path) != plan: raise ValueError('Frozen ablation plan changed')
    save(path, plan)
    print('Frozen', len(rows), 'utterances x', len(MARGINS), 'conditions')


def run():
    from run_qwen_alignment_comparison import source_case_words, validate_word_spans
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForTokenClassification
    plan = read(ROOT/'plan.private.json')
    for path, expected in plan['sources'].items():
        if sha(Path(path)) != expected: raise ValueError('Frozen source changed')
    _, signals = inputs()
    manifest = read(QROOT/'model_manifest.json')
    if manifest['revision'] != plan['model_revision']: raise ValueError('Model changed')
    for entry in manifest['files']:
        if sha(QROOT/'model'/entry['path']) != entry['sha256']: raise ValueError('Model artifact changed')
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(QROOT/'model', local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForTokenClassification.from_pretrained(QROOT/'model', dtype=torch.float32, device_map='cpu',
        local_files_only=True, trust_remote_code=False, attn_implementation='sdpa', output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')): raise ValueError('Incomplete model load')
    model.eval(); model.requires_grad_(False)
    metadata = {'plan_sha256': sha(ROOT/'plan.private.json'), 'torch': torch.__version__, 'transformers': transformers.__version__,
                'processor_sha256': sha(Path(inspect.getfile(type(processor)))), 'precision': 'FP32 CPU'}
    meta_path = ROOT/'runtime.json'
    if meta_path.exists() and read(meta_path) != metadata: raise ValueError('Runtime changed')
    save(meta_path, metadata)
    cache_path = ROOT/'alignments.private.json'
    results = read(cache_path) if cache_path.exists() else []
    cache = {(r['case_id'], r['margin_seconds']): r for r in results}
    for row in plan['rows']:
        supplied = source_case_words(row['reference'], row['canonical_words'])
        for margin in plan['margins_seconds']:
            if (row['case_id'], margin) in cache: continue
            first, last = round((row['native_start']-margin)*16000), round((row['native_end']+margin)*16000)
            signal = signals[row['session']]
            if first < 0 or last > len(signal): raise ValueError('Input outside verified audio')
            clip = signal[first:last].astype(np.float32)
            batch, word_lists = processor.prepare_forced_aligner_inputs(audio=[clip], transcript=' '.join(supplied), language='English',
                processor_kwargs={'return_tensors': 'pt', 'audio_kwargs': {'sampling_rate': 16000}})
            if [[w.upper().replace('’', "'") for w in wl] for wl in word_lists] != [row['canonical_words']]: raise ValueError('Changed reference')
            batch = batch.to('cpu', torch.float32)
            with torch.inference_mode(): output = model(**batch)
            if not torch.isfinite(output.logits).all(): raise ValueError('Invalid logits')
            raw = output.logits.argmax(-1)[0][batch['input_ids'][0] == model.config.timestamp_token_id].tolist()
            if len(raw) != 2*len(row['canonical_words']): raise ValueError('Missing timestamp markers')
            decoded = processor.decode_forced_alignment(logits=output.logits, input_ids=batch['input_ids'], word_lists=word_lists,
                                                        timestamp_token_id=model.config.timestamp_token_id)[0]
            alignment = validate_word_spans(decoded, row['canonical_words'], first/16000, last/16000)
            alignment.update(raw_timestamp_class_ids=raw, raw_timestamp_seconds=[i*processor.timestamp_segment_time/1000 for i in raw],
                             decoded_relative_items=decoded, input_start=first/16000, input_end=last/16000)
            if margin == .3:
                if raw != row['baseline_qwen']['raw_timestamp_class_ids'] or max(boundary_difference(alignment['words'], row['baseline_qwen']['words'])) > 1e-6:
                    raise ValueError('Control does not reproduce prior output')
            result = {'case_id': row['case_id'], 'cohort': row['cohort'], 'margin_seconds': margin, 'alignment': alignment}
            results.append(result); cache[(row['case_id'], margin)] = result; save(cache_path, results)
            print(len(results), '/', len(plan['rows'])*len(MARGINS), row['case_id'], margin, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args(); {'prepare': prepare, 'run': run}[args.stage]()
