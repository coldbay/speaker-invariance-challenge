"""Public-only MOSS comparison using every declared native target.

Reads input audio/index only; labels remain in a separate operator scorer.
CPU/native FP32 and CUDA/BF16 runs are separate versioned experiments.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time

from diarization_projection import map_enrollment, project_predictions, validate_segments
from make_pilot_condition_inputs import jobs
from evaluation_io import read, save, sha, read_jsonl, pcm

REVISION = '704aa4a9c304e8520be88901e0d1960158ef5b15'
CODE_REVISION = '79c675f0670cc2f824bcbcdd98263704f40f1f7e'


def validate_public_rows(rows):
    if any(r['split'] != 'public_candidate' for r in rows): raise ValueError('This runner is restricted to public candidate inputs')
    if len({r['clip_id'] for r in rows}) != len(rows): raise ValueError('Duplicate clip IDs')
    if any(set(s) & {'speaker', 'text', 'global_speaker'} for r in rows for s in r['segments']):
        raise ValueError('Target answers must not be supplied to inference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'])
    parser.add_argument('--limit-jobs', type=int); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    rows = read_jsonl(args.data/'inputs.jsonl')
    validate_public_rows(rows)
    variants = read_jsonl(args.conditions/'condition_inputs.jsonl')
    indexed = {(r['condition'], r['clip_id']): r for r in variants}
    planned = jobs(rows)
    if len(indexed) != len(variants) or set(indexed) != {(j['condition'], j['clip_id']) for j in planned}: raise ValueError('Condition inputs incomplete')
    for variant in variants:
        if sha(args.conditions/variant['audio']) != variant['input_wav_sha256']: raise ValueError('Condition changed')
    plan = {'version': 'notsofar-public-all-native-target-moss-v1', 'model_revision': REVISION, 'code_revision': CODE_REVISION,
        'input_sha256': sha(args.data/'inputs.jsonl'), 'conditions_sha256': sha(args.conditions/'condition_inputs.jsonl'),
        'device': args.device, 'dtype': args.dtype or ('float32' if args.device == 'cpu' else 'float16'),
        'max_new_tokens': 4096, 'do_sample': False, 'seed': 0, 'jobs': planned, 'labels_read': False,
        'official_score': False, 'private_data_allowed': False,
        'runner_sha256': sha(Path(__file__)), 'projection_sha256': sha(Path(__file__).with_name('diarization_projection.py'))}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'plan.json'
    if path.exists() and read(path) != plan: raise ValueError('Run differs; use a new output directory')
    save(path, plan)
    if args.prepare_only:
        print('Prepared', len(planned), 'all-target public jobs; no model loaded'); return
    if args.model_dir:
        manifest = read(args.model_dir/'download_manifest.json')
        if manifest['revision'] != REVISION: raise ValueError('Local model revision differs')
        for entry in manifest['files']:
            if sha(args.model_dir/entry['file']) != entry['sha256']: raise ValueError('Pinned model artifact changed')
    os.environ.setdefault('HF_HOME', str((args.output/'hf_cache').resolve()))
    os.environ.setdefault('NUMBA_CACHE_DIR', str((args.output/'numba_cache').resolve()))
    import torch
    from transformers import AutoProcessor, AutoModelForCausalLM
    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; select CPU explicitly or run on a GPU host')
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    runtime = {'packages': {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'moss-transcribe-diarize', 'av']},
        'device': args.device, 'dtype': plan['dtype'], 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None}
    runtime_path = args.output/'runtime.json'
    if runtime_path.exists() and read(runtime_path) != runtime: raise ValueError('Runtime differs; use a new output directory')
    save(runtime_path, runtime)
    model_id = args.model_dir if args.model_dir else 'OpenMOSS-Team/MOSS-Transcribe-Diarize'
    load_args = {'local_files_only': True} if args.model_dir else {'revision': REVISION}
    device = torch.device(args.device); dtype = getattr(torch, plan['dtype'])
    print('Loading pinned MOSS model', args.device, plan['dtype'], flush=True)
    model, loading = AutoModelForCausalLM.from_pretrained(model_id, **load_args, trust_remote_code=True,
        dtype=dtype, device_map={'': args.device}, attn_implementation='sdpa', output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')): raise ValueError('Incomplete model load')
    model.eval(); model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_id, **load_args, trust_remote_code=True)
    by_id = {r['clip_id']: r for r in rows}; signature = sha(path)
    for job in planned[:args.limit_jobs]:
        target = args.output/'jobs'/job['condition']/f"{job['clip_id']}.json"
        if target.exists():
            previous = read(target)
            if previous['plan_sha256'] != signature or not previous['completed']: raise ValueError('Resume mismatch')
            continue
        variant = indexed[(job['condition'], job['clip_id'])]
        source = args.conditions/variant['audio']; print('Starting', job['condition'], job['clip_id'], flush=True)
        started = time.monotonic(); last_report = started
        def progress(count, *unused):
            nonlocal last_report
            now = time.monotonic()
            if now-last_report > 20:
                print('Generated tokens', count, 'elapsed', round(now-started), 's', flush=True); last_report = now
        torch.manual_seed(0)
        result = generate_transcription(model, processor, build_transcription_messages(str(source.resolve())),
            max_new_tokens=4096, do_sample=False, device=device, dtype=dtype, token_callback=progress)
        total_seconds = len(pcm(source))/32000
        parsed = [{'start': float(s.start), 'end': float(s.end), 'speaker': str(s.speaker), 'text': s.text} for s in parse_transcript(result['text'])]
        segments = validate_segments(parsed, total_seconds)
        mapping, weights = map_enrollment(segments, variant['enrollment_intervals'])
        predictions = project_predictions(segments, mapping, by_id[job['clip_id']]['segments'], variant['conversation_offset_seconds'])
        save(target, {**result, 'job': job, 'plan_sha256': signature, 'completed': True, 'runtime': runtime,
            'segments_raw': parsed, 'segments': segments, 'speaker_mapping': mapping, 'enrollment_overlap_weights': weights,
            'predictions': predictions, 'conversation_offset_seconds': variant['conversation_offset_seconds'],
            'inference_seconds': time.monotonic()-started, 'reached_token_limit': result['generated_tokens'] >= 4096})
        print('Completed', target.name, round(time.monotonic()-started, 1), 'seconds', flush=True)
    completed = sum((args.output/'jobs'/j['condition']/f"{j['clip_id']}.json").exists() for j in planned)
    save(args.output/'completion.json', {'completed_jobs': completed, 'planned_jobs': len(planned), 'complete': completed == len(planned)})


if __name__ == '__main__': main()
