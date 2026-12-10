"""Frozen multi-session far-field diagnostic; never produces accepted gold."""
import argparse
from collections import Counter, defaultdict
import inspect
import json
from pathlib import Path

import numpy as np

from audit_candidate_metadata import IntervalUnion, load_chime
from audit_chime_falign import load_falign
from chime_ctc_pilot import normalize_reference, word_intervals
from chime_soft_end_alignment import align_with_end_prior
from compare_chime_official_alignment import read_wav
from run_chime_soft_end_comparison import read, save, sha, last_word_unrepaired, boundary_difference

ROOT = Path('.scratch/chime6_expanded_validation_20261110')
PILOT = Path('.scratch/chime6_alignment_20261109')
SYNC = Path('.scratch/chime6_sync_20261110')
QROOT = Path('.scratch/chime6_second_aligner_20261110')
VERSION = 'chime-expanded-farfield-validation-v1'


def spaced(rows, count):
    """Chronological coverage, without using any model output."""
    rows = sorted(rows, key=lambda r: (r['native_start'], r['case_id']))
    return [rows[i] for i in np.linspace(0, len(rows)-1, min(count, len(rows)), dtype=int)] if rows else []


def choose(rows):
    low = [r for r in rows if r['segment_overlap_proxy'] <= .1]
    high = [r for r in rows if r['segment_overlap_proxy'] > .1]
    selected = spaced(low, 2)+spaced(high, 2)
    selected_ids = {r['case_id'] for r in selected}
    selected += spaced([r for r in rows if r['case_id'] not in selected_ids], 4-len(selected))
    return sorted(selected, key=lambda r: r['native_start'])


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = read(SYNC/'official_audio_manifest.private.json')
    files = {r['session']: {'path': r['path'], 'sha256': r['excerpt_sha256'],
                             'source_md5': r['source_md5']} for r in manifest['files'] if r['role'] == 'far_field'}
    s01 = PILOT/'sources/audio/mirror_row0_first300s.wav'
    receipt = read(PILOT/'sources/pilot_source_manifest.json')
    expected = next(r['sha256'] for r in receipt['files'] if r['path'].replace('\\', '/') == 'audio/mirror_row0_first300s.wav')
    identity = read(SYNC/'sources/S01_mirror_identity.json')
    files['S01'] = {'path': str(s01), 'sha256': expected, 'identity_receipt': str(SYNC/'sources/S01_mirror_identity.json'),
                    'identity_receipt_sha256': sha(SYNC/'sources/S01_mirror_identity.json')}
    # Receipt was verified by the preceding official-source validation, not inferred here.
    if not (identity['official_full_wav_md5_matches'] and identity['existing_300s_pcm_exactly_matches_original']
            and identity['actual_md5'] == identity['official_expected_md5'] == 'f7284ca0f05a90191a5ef1009cf97bfb'):
        raise ValueError('S01 identity receipt missing')
    for item in files.values():
        if sha(Path(item['path'])) != item['sha256']: raise ValueError('Audio excerpt changed')
    sources = [PILOT/'pilot/alignment_proposals.private.json', SYNC/'comparison/alignments.private.json',
               PILOT/'word_boundary_sample_20261110_v2/manifest.private.json',
               Path('.scratch/dataset_audit_20261106/sources/chime6_CHiME6_transcriptions.tar.gz')]
    old = read(sources[0])['rows']+read(sources[1])
    excluded = {r['case_id'] for r in old}
    meetings = [m for m in load_chime(Path('.scratch/dataset_audit_20261106/sources')) if m.meeting_id in files]
    falign = load_falign(PILOT/'sources/falign')
    selected, pools = [], {}
    for meeting in sorted(meetings, key=lambda m: m.meeting_id):
        groups = defaultdict(list)
        for i, u in enumerate(meeting.utterances):
            case_id = f'{meeting.meeting_id}-{i:05d}'
            if (u.speaker == 'P26' or case_id in excluded or not u.lexical or u.flagged
                    or not (.5 <= u.end-u.start <= 8 and u.start >= .3 and u.end <= 299.7)): continue
            try: words, _ = normalize_reference(u.text)
            except ValueError: continue
            if not words: continue
            others = IntervalUnion((v.start, v.end) for v in meeting.utterances if v.speaker != u.speaker)
            related = [r for r in falign[meeting.meeting_id]['rows'] if r['speaker'] == u.speaker and r['start'] < u.end and r['end'] > u.start]
            groups[u.speaker].append({'case_id': case_id, 'session': meeting.meeting_id, 'speaker': u.speaker,
                'source_split': meeting.splits, 'reference': u.text, 'canonical_words': words,
                'native_start': u.start, 'native_end': u.end,
                'segment_overlap_proxy': others.coverage(u.start, u.end)/(u.end-u.start),
                'related_falign_end_proxy': max((r['end'] for r in related), default=None)})
        for speaker, rows in sorted(groups.items()):
            chosen = choose(rows); selected.extend(chosen)
            pools[meeting.meeting_id+'/'+speaker] = {'available': len(rows), 'selected': len(chosen)}
    plan = {'version': VERSION, 'audio': files, 'source_sha256': {str(p): sha(p) for p in sources},
        'selection': 'Per speaker, up to 2 <=10% and 2 >10% original-segment overlap proxy; chronological endpoints within each pool; fill shortages chronologically',
        'excluded_case_ids': sorted(excluded), 'excluded_speakers': ['P26'], 'pools': pools,
        'rows': selected, 'context_seconds': .3,
        'qwen': {'precision': 'fp32', 'source_case': True, 'revision': read(QROOT/'model_manifest.json')['revision']},
        'soft_prior': {'cap_nats': 4, 'margin_seconds': .08, 'scale_seconds': .16, 'slope': 2,
                       'eligibility': 'valid last-word interval with no native last-word repair; single-channel exploratory only'},
        'all_outputs_are_unverified': True, 'automatic_acceptance': False,
        'official_hard_count': None, 'user_review_complete': True}
    path = ROOT/'plan.private.json'
    if path.exists() and read(path) != plan: raise ValueError('Frozen expansion plan differs')
    save(path, plan)
    print('Frozen', len(selected), 'utterances', len(pools), 'speakers', len(files), 'sessions', flush=True)


def inputs():
    plan = read(ROOT/'plan.private.json')
    for path, expected in plan['source_sha256'].items():
        if sha(Path(path)) != expected: raise ValueError('Frozen source changed')
    signals = {}
    for meeting, item in plan['audio'].items():
        if sha(Path(item['path'])) != item['sha256']: raise ValueError('Frozen audio changed')
        signals[meeting] = read_wav(item['path'])[:, 0]
    return plan, signals


def get_clip(row, signals):
    first, last = round((row['native_start']-.3)*16000), round((row['native_end']+.3)*16000)
    signal = signals[row['session']]
    if first < 0 or last > len(signal): raise ValueError('Context outside verified audio')
    return signal[first:last].astype(np.float32), first/16000, last/16000


def run_qwen():
    from run_qwen_alignment_comparison import source_case_words, validate_word_spans
    import torch
    import transformers
    from transformers import AutoModelForTokenClassification, AutoProcessor
    plan, signals = inputs()
    manifest = read(QROOT/'model_manifest.json')
    if manifest['revision'] != plan['qwen']['revision']: raise ValueError('Model revision differs')
    for entry in manifest['files']:
        if sha(QROOT/'model'/entry['path']) != entry['sha256']: raise ValueError('Model artifact changed')
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(QROOT/'model', local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForTokenClassification.from_pretrained(QROOT/'model', dtype=torch.float32,
        device_map='cpu', local_files_only=True, trust_remote_code=False, attn_implementation='sdpa', output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Incomplete model load')
    model.eval(); model.requires_grad_(False)
    save(ROOT/'qwen_metadata.json', {'plan_sha256': sha(ROOT/'plan.private.json'), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'numpy': np.__version__,
        'loading': {key: list(loading.get(key, [])) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')},
        'processor_sha256': sha(Path(inspect.getfile(type(processor)))), 'precision': 'native FP32 CPU'})
    results = []
    for row in plan['rows']:
        clip, start, end = get_clip(row, signals)
        supplied = source_case_words(row['reference'], row['canonical_words'])
        batch, word_lists = processor.prepare_forced_aligner_inputs(audio=[clip], transcript=' '.join(supplied),
            language='English', processor_kwargs={'return_tensors': 'pt', 'audio_kwargs': {'sampling_rate': 16000}})
        if [[w.upper().replace('’', "'") for w in wl] for wl in word_lists] != [row['canonical_words']]:
            raise ValueError('Reference changed')
        batch = batch.to('cpu', torch.float32)
        with torch.inference_mode(): outputs = model(**batch)
        if not torch.isfinite(outputs.logits).all(): raise ValueError('Invalid logits')
        raw = outputs.logits.argmax(-1)[0][batch['input_ids'][0] == model.config.timestamp_token_id].tolist()
        if len(raw) != 2*len(row['canonical_words']): raise ValueError('Missing timestamp tokens')
        decoded = processor.decode_forced_alignment(logits=outputs.logits, input_ids=batch['input_ids'],
            word_lists=word_lists, timestamp_token_id=model.config.timestamp_token_id)[0]
        alignment = validate_word_spans(decoded, row['canonical_words'], start, end)
        alignment.update(raw_timestamp_class_ids=raw, raw_timestamp_seconds=[i*processor.timestamp_segment_time/1000 for i in raw],
                         decoded_relative_items=decoded, input_start=start, input_end=end)
        results.append({'case_id': row['case_id'], 'alignment': alignment})
        save(ROOT/'qwen.private.json', results)
        print('qwen', len(results), '/', len(plan['rows']), alignment['status'], flush=True)


def run_ctc():
    import onnxruntime as ort
    plan, signals = inputs()
    qwen = {r['case_id']: r['alignment'] for r in read(ROOT/'qwen.private.json')}
    if len(qwen) != len(plan['rows']): raise ValueError('Incomplete Qwen run')
    helper = PILOT/'sources/alignment_helper'
    receipt = read(PILOT/'sources/pilot_source_manifest.json')
    for entry in receipt['files']:
        path = entry['path'].replace('\\', '/')
        if path.startswith('alignment_helper/') and sha(PILOT/'sources'/path) != entry['sha256']:
            raise ValueError('CTC artifact changed')
    vocab = read(helper/'vocab.json')
    options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(helper/'onnx/model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    save(ROOT/'ctc_metadata.json', {'plan_sha256': sha(ROOT/'plan.private.json'), 'onnxruntime': ort.__version__,
                                  'numpy': np.__version__, 'providers': session.get_providers()})
    results = []
    for row in plan['rows']:
        clip, start, end = get_clip(row, signals)
        clip = ((clip-clip.mean())/np.sqrt(clip.var()+1e-7)).reshape(1, -1).astype(np.float32)
        logits = session.run(None, {'input_values': clip})[0][0]
        baseline = word_intervals(logits, row['canonical_words'], vocab, start, end)
        result = {'case_id': row['case_id'], 'baseline_words': baseline, 'soft_alignment': None,
                  'soft_eligible': last_word_unrepaired(qwen[row['case_id']])}
        if result['soft_eligible']:
            anchor = qwen[row['case_id']]['words'][-1]['end']
            aligned = align_with_end_prior(logits, row['canonical_words'], vocab, start, end, [anchor], 4)
            if max(boundary_difference(aligned.pop('baseline_words'), baseline)) > 1e-6: raise ValueError('Baseline differs')
            result['soft_alignment'] = aligned
        results.append(result); save(ROOT/'ctc.private.json', results)
        print('ctc', len(results), '/', len(plan['rows']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'qwen', 'ctc'])
    args = parser.parse_args()
    {'prepare': prepare, 'qwen': run_qwen, 'ctc': run_ctc}[args.stage]()
