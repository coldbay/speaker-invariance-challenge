"""Independent NAR timestamp proposals on the frozen CTC comparison inputs.

Official Qwen weights are immutable. The primary run uses native FP32, with
an optional CPU INT8 control. Raw class predictions and native monotonic
timestamp repair are retained separately, including invalid spans.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from chime_ctc_pilot import normalize_reference
from compare_chime_official_alignment import read_wav

ROOT = Path('.scratch/chime6_second_aligner_20261110')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('NUMBA_CACHE_DIR', str((ROOT/'numba_cache').resolve()))


def quantize_low_memory(model):
    import torch
    from torch.ao.nn.quantized.dynamic import Linear
    from torch.ao.quantization import default_dynamic_qconfig
    supported = torch.backends.quantized.supported_engines
    engine = 'onednn' if 'onednn' in supported else 'fbgemm'
    if engine not in supported:
        raise ValueError('No supported CPU INT8 engine')
    torch.backends.quantized.engine = engine
    converted = []
    model.requires_grad_(False)
    def visit(module, prefix=''):
        with torch.no_grad():
            for parameter in module.parameters(recurse=False):
                if parameter.is_floating_point(): parameter.data = parameter.data.float()
            for name, buffer in module.named_buffers(recurse=False):
                if buffer.is_floating_point(): module._buffers[name] = buffer.float()
        for name, child in list(module.named_children()):
            full = prefix+'.'+name if prefix else name
            if isinstance(child, torch.nn.Linear):
                child.float(); child.qconfig = default_dynamic_qconfig
                module._modules[name] = Linear.from_float(child)
                converted.append(full)
            else:
                visit(child, full)
    visit(model)
    model.eval()
    return converted


def validate_word_spans(decoded, expected, offset, clip_end):
    tokens = [str(item['text']).strip().upper().replace('’', "'") for item in decoded]
    if tokens != expected:
        return {'status': 'reference_token_mismatch', 'words': [], 'decoded': decoded}
    words = []
    for item, word in zip(decoded, expected):
        start, end = offset+float(item['start_time']), offset+float(item['end_time'])
        flags = []
        if not np.isfinite(start) or not np.isfinite(end): flags.append('nonfinite')
        if end <= start: flags.append('nonpositive_duration')
        if start < offset-1e-7 or end > clip_end+1e-7: flags.append('outside_audio_input')
        words.append({'word': word, 'start': start, 'end': end, 'flags': flags,
                      'valid_interval': not flags})
    return {'status': 'unverified_proposal' if all(w['valid_interval'] for w in words)
            else 'contains_invalid_intervals', 'words': words}


def source_case_words(text, expected):
    plain = re.sub(r'\[[^\]]*\]|<[^>]*>', ' ', text).replace('’', "'")
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", plain)
    if [w.upper() for w in words] != expected:
        raise ValueError('Case-preserving reference differs from canonical words')
    return words


def main():
    import torch
    import transformers
    from transformers import AutoModelForTokenClassification, AutoProcessor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-name', default='results_fp32_source')
    parser.add_argument('--limit-dev', type=int)
    parser.add_argument('--skip-review', action='store_true')
    parser.add_argument('--precision', choices=['int8', 'fp32'], default='fp32')
    parser.add_argument('--text-case', choices=['canonical', 'source'], default='source')
    args = parser.parse_args()
    out = ROOT/args.output_name; out.mkdir(parents=True, exist_ok=True)
    baseline_root = Path('.scratch/chime6_sync_20261110')
    baseline_path = baseline_root/'comparison/alignments.private.json'
    baseline = json.loads(baseline_path.read_text())
    plan = json.loads((ROOT/'comparison_plan.json').read_text())
    if hashlib.sha256(baseline_path.read_bytes()).hexdigest() != plan['baseline_input_sha256']:
        raise ValueError('Baseline cohort differs from preregistered inputs')
    manifest = json.loads((ROOT/'model_manifest.json').read_text())
    for item in manifest['files']:
        sha = hashlib.sha256()
        with (ROOT/'model'/item['path']).open('rb') as file:
            while chunk := file.read(1048576): sha.update(chunk)
        if sha.hexdigest() != item['sha256']:
            raise ValueError('Pinned Qwen artifact changed')
    audio_manifest = json.loads((baseline_root/'official_audio_manifest.private.json').read_text())
    near_receipt = next(x for x in audio_manifest['files'] if x['role'] == 'close_talk')
    far_receipt = next(x for x in audio_manifest['files'] if x['role'] == 'far_field' and x['session'] == near_receipt['session'])
    for receipt in (near_receipt, far_receipt):
        if hashlib.sha256(Path(receipt['path']).read_bytes()).hexdigest() != receipt['excerpt_sha256']:
            raise ValueError('Verified official excerpt changed')
    near, far = read_wav(near_receipt['path']), read_wav(far_receipt['path'])
    signals = {'far_array': far[:, 0], 'near_left': near[:, 0], 'near_right': near[:, 1]}
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(ROOT/'model', local_files_only=True, trust_remote_code=False)
    print('loading official model', flush=True)
    model, loading = AutoModelForTokenClassification.from_pretrained(
        ROOT/'model', dtype=torch.float32 if args.precision == 'fp32' else torch.bfloat16,
        device_map='cpu', local_files_only=True,
        trust_remote_code=False, attn_implementation='sdpa', output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError('Official model did not load completely: '+str(loading))
    if args.precision == 'int8':
        print('quantizing CPU linear layers', flush=True)
        converted = quantize_low_memory(model)
    else:
        converted = []; model.eval(); model.requires_grad_(False)
    print('ready', args.precision, len(converted), 'INT8 Linear layers', flush=True)
    processor_file = Path(inspect.getfile(type(processor)))
    metadata = {'version': f'qwen-native-{args.precision}-{args.text_case}-cpu-alignment-v1',
        'model': manifest['repo'], 'revision': manifest['revision'],
        'runtime': {'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__},
        'quantization': (f'per-Linear dynamic INT8 {torch.backends.quantized.engine}; remaining parameters FP32; official files unchanged'
                         if args.precision == 'int8' else 'none; native FP32 CPU'),
        'converted_linear_count': len(converted), 'converted_linear_names': converted,
        'model_loading_info': {key: list(loading.get(key, [])) for key in
                               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')},
        'native_timestamp_grid_ms': processor.timestamp_segment_time,
        'native_timestamp_repair': 'official processor longest nondecreasing subsequence + snapping/interpolation',
        'processor_source_sha256': hashlib.sha256(processor_file.read_bytes()).hexdigest(),
        'context_margin_seconds': .3, 'official_scores_modified': False, 'final_gold': False,
        'reference_text_case': args.text_case,
        'word_policy': 'fixed canonical reference; zero-length, reverse and out-of-input spans retained and flagged',
        'baseline_sha256': plan['baseline_input_sha256'],
        'limit_dev': args.limit_dev, 'skip_review': args.skip_review}
    cache = {}
    cache_path = out/'inference_cache.private.json'
    signature = hashlib.sha256(json.dumps({k: metadata[k] for k in ('version', 'model', 'revision', 'quantization', 'baseline_sha256')}, sort_keys=True).encode()).hexdigest()
    if cache_path.exists():
        saved = json.loads(cache_path.read_text())
        if saved['signature'] != signature:
            raise ValueError('Cannot reuse outputs from a different model/input version')
        previous_metadata_path = out/'run_metadata.json'
        if previous_metadata_path.exists():
            previous_metadata = json.loads(previous_metadata_path.read_text())
            for field in ('runtime', 'processor_source_sha256', 'native_timestamp_grid_ms', 'reference_text_case'):
                if previous_metadata.get(field) != metadata.get(field):
                    raise ValueError('Cannot reuse cached inference after runtime/processor change')
        cache = saved['items']
    (out/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    def infer(key, signal, start, end, expected, source_text):
        first, last = round((start-.3)*16000), round((end+.3)*16000)
        if first < 0 or last > len(signal):
            raise ValueError('Input context outside verified excerpt')
        clip = signal[first:last].astype(np.float32)
        supplied = source_case_words(source_text, expected) if args.text_case == 'source' else expected
        input_sha = hashlib.sha256(clip.tobytes()+json.dumps([first, last, supplied]).encode()).hexdigest()
        if key in cache:
            if cache[key]['input_sha256'] != input_sha:
                raise ValueError('Cached audio/reference changed')
            return cache[key]
        inputs, word_lists = processor.prepare_forced_aligner_inputs(
            audio=[clip], transcript=' '.join(supplied), language='English',
            processor_kwargs={'return_tensors': 'pt', 'audio_kwargs': {'sampling_rate': 16000}})
        if [[w.upper().replace('’', "'") for w in wl] for wl in word_lists] != [expected]:
            raise ValueError('Processor changed canonical reference units: '+str(word_lists))
        inputs = inputs.to('cpu', torch.float32)
        started = time.monotonic()
        with torch.inference_mode():
            outputs = model(**inputs)
        if not torch.isfinite(outputs.logits).all():
            raise ValueError('Nonfinite model logits')
        timestamp_mask = inputs['input_ids'][0] == model.config.timestamp_token_id
        raw_ids = outputs.logits.argmax(dim=-1)[0][timestamp_mask].tolist()
        if len(raw_ids) != 2*len(expected):
            raise ValueError('Unexpected number of native timestamp markers')
        decoded = processor.decode_forced_alignment(
            logits=outputs.logits, input_ids=inputs['input_ids'], word_lists=word_lists,
            timestamp_token_id=model.config.timestamp_token_id)[0]
        result = validate_word_spans(decoded, expected, first/16000, last/16000)
        result.update(input_sha256=input_sha, input_start=first/16000, input_end=last/16000,
            supplied_reference_words=supplied,
            raw_timestamp_class_ids=raw_ids, raw_timestamp_seconds=[v*processor.timestamp_segment_time/1000 for v in raw_ids],
            decoded_relative_items=decoded, forward_elapsed_seconds=time.monotonic()-started)
        cache[key] = result
        temporary = cache_path.with_suffix('.partial')
        temporary.write_text(json.dumps({'signature': signature, 'items': cache}, ensure_ascii=False), encoding='utf-8')
        temporary.replace(cache_path)
        print(key, result['status'], f"{result['forward_elapsed_seconds']:.2f}s", flush=True)
        return result

    results = []
    for old in baseline[:args.limit_dev]:
        current = {k: old[k] for k in ('case_id', 'speaker', 'reference', 'native_start', 'native_end', 'proxy_tier')}
        expected = [w['word'] for w in old['channels']['far_array']['words']]
        current['channels'] = {name: infer(old['case_id']+'/'+name, signal, old['native_start'], old['native_end'], expected, old['reference'])
                               for name, signal in signals.items()}
        results.append(current)
        (out/'dev_alignments.private.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    if not args.skip_review:
        selection = Path('.scratch/chime6_alignment_20261109/word_boundary_sample_20261110_v2')
        decision = json.loads((selection/'manifest.private.json').read_text())
        if hashlib.sha256((selection/'manifest.private.json').read_bytes()).hexdigest() != plan['selection_manifest_sha256']:
            raise ValueError('Review selection changed after comparison plan')
        reviewed = json.loads((selection/'active_review.private.json').read_text())['rows']
        mirror_root = Path('.scratch/chime6_alignment_20261109/sources')
        mirror_path = mirror_root/'audio/mirror_row0_first300s.wav'
        mirror_receipt = json.loads((mirror_root/'pilot_source_manifest.json').read_text())
        expected_mirror_sha = next(e['sha256'] for e in mirror_receipt['files']
                                  if e['path'].replace('\\', '/') == 'audio/mirror_row0_first300s.wav')
        if hashlib.sha256(mirror_path.read_bytes()).hexdigest() != expected_mirror_sha:
            raise ValueError('Verified S01 excerpt has changed')
        mirror = read_wav(mirror_path)[:, 0]
        reviewed_results = []
        for row in reviewed:
            expected, _ = normalize_reference(row['reference'])
            if [w['word'] for w in row['words']] != expected:
                raise ValueError('Reviewed tokens differ from original reference')
            result = infer(row['case_id']+'/review_far', mirror, row['native_start'], row['native_end'], expected, row['reference'])
            reviewed_results.append({'case_id': row['case_id'],
                'original_review_number': decision['original_review_numbers'][row['case_id']],
                'reference_status': row['status'], 'alignment': result})
        (out/'review_alignments.private.json').write_text(json.dumps(reviewed_results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('independent aligner inference complete', flush=True)


if __name__ == '__main__':
    main()
