"""Compare official close/far CTC proposals and residual timing on dev audio.

Preserves references, native utterance boundaries and pilot versions. Neither
model emissions nor published merged speech segments are word-level gold.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from audit_candidate_metadata import IntervalUnion, classify, load_chime
from audit_chime_falign import load_falign
from chime_ctc_pilot import normalize_reference, word_intervals

VERSION = 'official-chime-close-far-comparison-v1'


def read_wav(path):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getframerate(), wav.getsampwidth()) != (16000, 2):
            raise ValueError('Expected official PCM16, 16kHz')
        channels = wav.getnchannels()
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').reshape(-1, channels).astype(np.float32)/32768


def envelope(samples, stride=160):
    emphasized = np.diff(samples, prepend=samples[0])
    count = len(emphasized)//stride
    return np.log(np.sqrt(np.mean(emphasized[:count*stride].reshape(count, stride)**2, axis=1))+1e-6)


def lag_scan(near_env, far_env, start, end, max_lag=100):
    """Positive lag: far(t+lag) matches near(t), on a 10ms envelope grid."""
    first, last = round(start*100), round(end*100)
    values = []
    for lag in range(-max_lag, max_lag+1):
        left, right = max(first, -lag), min(last, len(near_env), len(far_env)-lag)
        a, b = near_env[left:right].astype(float), far_env[left+lag:right+lag].astype(float)
        if len(a) < 30 or a.std() < 1e-8 or b.std() < 1e-8:
            continue
        score = float(np.corrcoef(a, b)[0, 1])
        values.append((score, lag))
    if not values:
        return {'status': 'insufficient_signal'}
    score, lag = max(values)
    return {'status': 'diagnostic_only', 'far_lag_seconds': lag/100,
            'peak_envelope_correlation': score, 'search_boundary_peak': abs(lag) == max_lag,
            'automatic_shift_applied': False}


def describe(values):
    return None if not values else {'n': len(values), 'median': float(np.median(values)),
                                    'p25': float(np.percentile(values, 25)), 'p75': float(np.percentile(values, 75))}


def paired_boundary_audit(rows):
    result = []
    for row in rows:
        channels = row['channels']
        words = [channels[name]['words'] for name in ('far_array', 'near_left', 'near_right')]
        if not all(words):
            continue
        if not ([w['word'] for w in words[0]] == [w['word'] for w in words[1]] == [w['word'] for w in words[2]]):
            raise ValueError('Cross-channel reference words differ')
        for i, (far, left, right) in enumerate(zip(*words)):
            difference = max(abs(left[k]-right[k]) for k in ('start', 'end'))
            result.append({'case_id': row['case_id'], 'word_index': i, 'word': far['word'],
                           'near_left_interval': [left['start'], left['end']],
                           'near_right_interval': [right['start'], right['end']],
                           'far_interval': [far['start'], far['end']],
                           'near_channel_max_boundary_difference_seconds': difference})
    differences = [r['near_channel_max_boundary_difference_seconds'] for r in result]
    return {'warning': 'Agreement between two channels using one model is not proof of accuracy.',
            'unique_words': len(result), 'near_channel_boundary_difference_seconds': describe(differences),
            'within_20ms': sum(v <= .0200001 for v in differences),
            'within_50ms': sum(v <= .0500001 for v in differences),
            'within_100ms': sum(v <= .1000001 for v in differences),
            'over_100ms': sum(v > .1000001 for v in differences), 'rows': result}


def main():
    import onnxruntime as ort
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.scratch/chime6_sync_20261110'))
    args = parser.parse_args()
    original_root = Path('.scratch/dataset_audit_20261106/sources')
    helper = Path('.scratch/chime6_alignment_20261109/sources/alignment_helper')
    helper_receipt = json.loads((helper.parent/'pilot_source_manifest.json').read_text())
    for entry in helper_receipt['files']:
        relative = entry['path'].replace('\\', '/')
        if relative.startswith('alignment_helper/'):
            sha = hashlib.sha256()
            with (helper.parent/relative).open('rb') as file:
                while chunk := file.read(1048576): sha.update(chunk)
            if sha.hexdigest() != entry['sha256']:
                raise ValueError('Alignment helper differs from pinned pilot model')
    manifest = json.loads((args.root/'official_audio_manifest.private.json').read_text())
    if not manifest['complete_pilot_pair'] or not all(f['official_md5_matches'] for f in manifest['files']):
        raise ValueError('Official audio identity has not been verified')
    near_receipt = next(f for f in manifest['files'] if f['role'] == 'close_talk')
    mid = near_receipt['session']
    far_receipt = next(f for f in manifest['files'] if f['role'] == 'far_field' and f['session'] == mid)
    for receipt in (near_receipt, far_receipt):
        if hashlib.sha256(Path(receipt['path']).read_bytes()).hexdigest() != receipt['excerpt_sha256']:
            raise ValueError('Official excerpt has changed since verification')
    near, far = read_wav(near_receipt['path']), read_wav(far_receipt['path'])
    speaker = Path(near_receipt['path']).stem.split('_')[1]
    if near.shape[1] != 2 or far.shape[1] != 1:
        raise ValueError('Expected binaural stereo and array mono')
    meeting = next(m for m in load_chime(original_root) if m.meeting_id == mid)
    others = IntervalUnion((u.start, u.end) for u in meeting.utterances if u.speaker != speaker)
    horizon = min(len(near), len(far))/16000
    candidates = [(i, u) for i, u in enumerate(meeting.utterances) if u.speaker == speaker
                  and .3 <= u.end-u.start <= 15 and u.start >= .3 and u.end+.3 <= horizon
                  and u.lexical and not u.flagged]
    anchors = [(i, u) for i, u in candidates if u.end-u.start >= 1
               and others.coverage(u.start, u.end)/(u.end-u.start) <= .05]
    if len(anchors) > 20:
        anchors = [anchors[i] for i in np.linspace(0, len(anchors)-1, 20, dtype=int)]
    signals = {'far_array': far[:, 0], 'near_left': near[:, 0], 'near_right': near[:, 1]}
    envelopes = {name: envelope(audio) for name, audio in signals.items()}
    sync, quality = [], {}
    for name, signal in signals.items():
        quality[name] = {'zero_sample_fraction': float(np.mean(signal == 0)),
                         'clipped_sample_fraction': float(np.mean(np.abs(signal) >= .999)),
                         'rms_dbfs': float(20*np.log10(np.sqrt(np.mean(signal**2))+1e-12))}
    for channel in ('near_left', 'near_right'):
        for index, u in anchors:
            sync.append({'case_id': f'{mid}-{index:05d}', 'channel': channel,
                         'start': u.start, 'end': u.end,
                         **lag_scan(envelopes[channel], envelopes['far_array'], u.start, u.end)})
    vocab = json.loads((helper/'vocab.json').read_text())
    options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(helper/'onnx/model.onnx'), sess_options=options,
                                  providers=['CPUExecutionProvider'])
    derived = load_falign(Path('.scratch/chime6_alignment_20261109/sources/falign'))[mid]['rows']
    own_index = IntervalUnion((r['start'], r['end']) for r in derived if r['speaker'] == speaker)
    results = []
    for index, u in candidates:
        duration = u.end-u.start; fraction = others.coverage(u.start, u.end)/duration
        item = {'case_id': f'{mid}-{index:05d}', 'speaker': speaker, 'reference': u.text,
                'native_start': u.start, 'native_end': u.end,
                'original_segment_overlap_proxy': fraction, 'proxy_tier': classify(duration, fraction),
                'human_verified': False, 'channels': {}}
        related = [r for r in derived if r['speaker'] == speaker and r['start'] < u.end and r['end'] > u.start]
        fa_end = max((r['end'] for r in related), default=None)
        for name, signal in signals.items():
            try:
                words, removed = normalize_reference(u.text)
                first, last = round((u.start-.3)*16000), round((u.end+.3)*16000)
                clip = signal[first:last]
                clip = ((clip-clip.mean())/np.sqrt(clip.var()+1e-7)).reshape(1, -1).astype(np.float32)
                logits = session.run(None, {'input_values': clip})[0][0]
                aligned = word_intervals(logits, words, vocab, first/16000, last/16000)
                item['channels'][name] = {'status': 'unverified_alignment_proposal', 'words': aligned,
                    'removed_nonlexical_annotations': removed, 'related_falign_end': fa_end,
                    'last_word_end_after_falign_seconds': None if fa_end is None else max(0, aligned[-1]['end']-fa_end),
                    'word_seconds_outside_falign_sum': sum(max(0, w['end']-w['start']-own_index.coverage(w['start'], w['end'])) for w in aligned)}
            except ValueError as exc:
                item['channels'][name] = {'status': 'manual_alignment_needed', 'reason': str(exc), 'words': []}
        results.append(item)
        print(item['case_id'], len(item['channels']['far_array']['words']), flush=True)
    summary = {'version': VERSION, 'session': mid, 'speaker': speaker,
               'annotation_helper_model': helper_receipt['model'],
               'annotation_helper_revision': helper_receipt['model_revision'],
               'annotation_helper_runtime': {'onnxruntime': ort.__version__, 'numpy': np.__version__,
                                             'providers': session.get_providers()},
               'alignment_context_margin_seconds': .3, 'frame_stride_seconds': .02,
               'near_file': near_receipt['path'], 'far_file': far_receipt['path'],
               'source_identity': 'both full original WAV MD5s match pinned official hashes',
               'excerpt_seconds': horizon, 'native_utterances': len(results),
               'proxy_types': dict(Counter(r['proxy_tier'] for r in results)),
               'channels': {}, 'sync': {}, 'quality': quality,
               'gold_word_timing_verified': False, 'human_reviewed_S01_sample_reused_as_dev_gold': False,
               'official_hard_count': None, 'automatic_clock_correction_applied': False,
               'warning': 'Emission support and merged-region agreement are diagnostics, not word accuracy.'}
    for name in signals:
        rows = [r['channels'][name] for r in results if r['channels'][name]['words']]
        word_list = [w for r in rows for w in r['words']]
        tails = [r['last_word_end_after_falign_seconds'] for r in rows if r['last_word_end_after_falign_seconds'] is not None]
        summary['channels'][name] = {'proposals': len(rows), 'words': len(word_list),
            'word_emission_support_not_confidence': describe([w['mean_token_posterior_not_calibrated_confidence'] for w in word_list]),
            'tail_gap_seconds': describe(tails), 'tail_gaps_over_20ms_diagnostic': sum(t > .0200001 for t in tails),
            'word_seconds_outside_falign_sum': sum(r['word_seconds_outside_falign_sum'] for r in rows)}
    for name in ('near_left', 'near_right'):
        windows = [r for r in sync if r['channel'] == name and 'far_lag_seconds' in r]
        summary['sync'][name] = {'windows': len(windows),
            'far_lag_seconds': describe([r['far_lag_seconds'] for r in windows]),
            'peak_envelope_correlation': describe([r['peak_envelope_correlation'] for r in windows]),
            'boundary_peaks': sum(r['search_boundary_peak'] for r in windows)}
    out = args.root/'comparison'; out.mkdir(exist_ok=True)
    paired = paired_boundary_audit(results)
    summary['paired_boundary_diagnostic'] = {k: v for k, v in paired.items() if k != 'rows'}
    for name, obj in [('summary.json', summary), ('alignments.private.json', results), ('sync_windows.private.json', sync),
                      ('paired_word_boundaries.private.json', paired)]:
        (out/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
