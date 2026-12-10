"""Independent CPU ASR reference on the same four public baseline inputs.

No labels, reference transcripts, or private inputs are read by inference.
Preserves raw token IDs/durations and official processor timestamp outputs.
"""
import argparse
import importlib.metadata
import os
from pathlib import Path
import time

import numpy as np

from evaluation_io import read, read_jsonl, save, sha, pcm
from run_notsofar_public_moss import validate_public_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.scratch/notsofar_expanded_20261110'))
    p.add_argument('--model-root', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); data = args.root/'prepared/public_candidate'; conditions = args.root/'conditions/public_candidate'
    rows = read_jsonl(data/'inputs.jsonl'); validate_public_rows(rows)
    variants = [v for v in read_jsonl(conditions/'condition_inputs.jsonl') if v['condition'] == 'pad0000ms_fwd']
    if {v['clip_id'] for v in variants} != {r['clip_id'] for r in rows}: raise ValueError('Baseline cohort incomplete')
    receipt = read(args.model_root/'download_manifest.json'); model_path = args.model_root/'model'
    for entry in receipt['files']:
        if sha(model_path/entry['file']) != entry['sha256']: raise ValueError('Model artifact changed')
    if args.output.exists(): raise FileExistsError('Keep completed or partial runs immutable')
    args.output.mkdir(parents=True)
    os.environ['HF_HOME'] = str((args.output/'hf_cache').resolve())
    os.environ['NUMBA_CACHE_DIR'] = str((args.output/'numba_cache').resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from transformers import AutoModelForTDT, AutoProcessor
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.manual_seed(0)
    runtime = {'packages': {n: importlib.metadata.version(n) for n in ('torch','transformers','tokenizers')},
               'device': 'cpu', 'dtype': 'float32', 'threads': 4}
    plan = {'version': 'notsofar-public-independent-parakeet-asr-v1', 'model': receipt['model'], 'model_revision': receipt['revision'],
            'download_manifest_sha256': sha(args.model_root/'download_manifest.json'), 'input_sha256': sha(data/'inputs.jsonl'),
            'conditions_sha256': sha(conditions/'condition_inputs.jsonl'), 'jobs': variants,
            'runtime': runtime, 'inference_code_sha256': sha(Path(__file__)), 'labels_read': False,
            'reference_transcripts_read': False, 'private_data_allowed': False, 'official_score': False,
            'purpose': 'ASR-only reference; no diarization and no integrated-model ranking', 'do_sample': False}
    save(args.output/'plan.json', plan)
    print('Loading verified Parakeet on CPU FP32',flush=True)
    model, loading = AutoModelForTDT.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('Incomplete reference model load: '+str(loading))
    model.eval(); model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    for index, variant in enumerate(variants, 1):
        path = conditions/variant['audio']
        if sha(path) != variant['input_wav_sha256']: raise ValueError('Condition PCM changed')
        audio = np.frombuffer(pcm(path), dtype='<i2').astype(np.float32)/32768
        started = time.perf_counter()
        features = processor(audio, sampling_rate=16000, return_tensors='pt')
        with torch.inference_mode(): output = model.generate(**features, return_dict_in_generate=True, do_sample=False)
        decoded, timestamps = processor.decode(output.sequences, durations=output.durations, skip_special_tokens=True)
        result = {'clip_id': variant['clip_id'], 'condition': variant['condition'], 'plan_sha256': sha(args.output/'plan.json'),
            'input_wav_sha256': variant['input_wav_sha256'], 'conversation_offset_seconds': variant['conversation_offset_seconds'],
            'text': decoded, 'token_timestamps': timestamps, 'token_ids': output.sequences.cpu().tolist(),
            'token_durations': output.durations.cpu().tolist(),
            'token_pieces': [processor.tokenizer.convert_ids_to_tokens(ids) for ids in output.sequences.cpu().tolist()],
            'inference_seconds': time.perf_counter()-started, 'complete': True}
        save(args.output/'jobs'/f'{variant["clip_id"]}.json', result)
        print(index, '/',len(variants),variant['clip_id'],round(result['inference_seconds'],2),'s',flush=True)
    save(args.output/'completion.json', {'planned_jobs': len(variants), 'completed_jobs': len(variants), 'complete': True})


if __name__ == '__main__': main()
