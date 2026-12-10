"""Small CPU forced-alignment pilot; outputs unreviewed annotation proposals.

CTC Viterbi uses the supplied reference, not recognized replacement text.
This far-field/microphone-unverified pilot cannot establish final word gold.
"""
import argparse
import json
from pathlib import Path
import re
import wave

import numpy as np

VERSION = 'chime-ctc-pilot-v1-unreviewed-20ms'


def normalize_reference(text):
    removed = re.findall(r'\[[^\]]*\]|<[^>]*>', text)
    plain = re.sub(r'\[[^\]]*\]|<[^>]*>', ' ', text).upper().replace('’', "'")
    if re.search(r'[^A-Z\s\x20-\x40\x5b-\x60\x7b-\x7e]', plain) or re.search(r'\d', plain):
        raise ValueError('Reference needs explicit text normalization')
    words = re.findall(r"[A-Z]+(?:'[A-Z]+)*", plain)
    if not words:
        raise ValueError('No supported lexical reference')
    return words, removed


def ctc_viterbi(log_probs, target, blank=0):
    """Return expanded-state path; repeated labels must pass through blank."""
    probs = np.asarray(log_probs)
    if probs.ndim != 2 or not len(probs) or not target or blank in target:
        raise ValueError('Invalid CTC input')
    if max(target) >= probs.shape[1] or min(target) < 0 or not np.all(np.isfinite(probs)):
        raise ValueError('Invalid CTC labels or emissions')
    labels = np.full(2*len(target)+1, blank, dtype=np.int64)
    labels[1::2] = target
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    previous = np.full(len(labels), -np.inf)
    previous[0], previous[1] = probs[0, blank], probs[0, target[0]]
    trace = np.zeros((len(probs), len(labels)), dtype=np.int8)
    for t in range(1, len(probs)):
        stay = previous
        one = np.r_[-np.inf, previous[:-1]]
        two = np.r_[-np.inf, -np.inf, previous[:-2]]
        two[~skip] = -np.inf
        choices = np.stack((stay, one, two))
        trace[t] = np.argmax(choices, axis=0)
        previous = np.max(choices, axis=0)+probs[t, labels]
    state = len(labels)-1 if previous[-1] >= previous[-2] else len(labels)-2
    if not np.isfinite(previous[state]):
        raise ValueError('Reference cannot fit available CTC frames')
    path = np.zeros(len(probs), dtype=np.int64)
    for t in range(len(probs)-1, -1, -1):
        path[t] = state
        if t:
            state -= int(trace[t, state])
    if state not in (0, 1):
        raise ValueError('Backtracking did not reach initial state')
    return path


def word_intervals(logits, words, vocab, offset, clip_end):
    text = '|'.join(words)
    if any(char not in vocab for char in text):
        raise ValueError('Out-of-vocabulary reference')
    target = [vocab[c] for c in text]
    shifted = logits-logits.max(axis=-1, keepdims=True)
    log_probs = shifted-np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    path = ctc_viterbi(log_probs, target, vocab['<pad>'])
    result, position = [], 0
    for word in words:
        char_positions = list(range(position, position+len(word)))
        frames = np.flatnonzero(np.isin(path, [2*p+1 for p in char_positions]))
        if len(frames) == 0:
            raise ValueError('A reference word has no aligned frames')
        # Seven feature-convolution layers: stride 320 samples, RF 400 samples.
        # Frame cells centered at 12.5ms, 20ms grid; not forced into a min duration.
        left = max(offset, offset+.0125+int(frames[0])*.02-.01)
        right = min(clip_end, offset+.0125+int(frames[-1])*.02+.01)
        values = []
        for p in char_positions:
            on = np.flatnonzero(path == 2*p+1)
            values.extend(log_probs[on, target[p]].tolist())
        result.append({'word': word, 'start': left, 'end': right,
                       'mean_token_posterior_not_calibrated_confidence': float(np.exp(np.mean(values)))})
        position += len(word)+1
    return result


def main():
    import onnxruntime as ort
    from audit_candidate_metadata import load_chime
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.scratch/chime6_alignment_20261109'))
    args = parser.parse_args()
    source, output = args.root/'sources', args.root/'pilot'
    output.mkdir(parents=True, exist_ok=True)
    queue = json.loads((args.root/'analysis/pilot_queue.private.json').read_text())
    meeting = next(m for m in load_chime(Path('.scratch/dataset_audit_20261106/sources')) if m.meeting_id == 'S01')
    horizon = max(c['end'] for c in queue)+1
    vocab = json.loads((source/'alignment_helper/vocab.json').read_text())
    options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(source/'alignment_helper/onnx/model.onnx'), sess_options=options,
                                  providers=['CPUExecutionProvider'])
    with wave.open(str(source/'audio/mirror_row0_first300s.wav'), 'rb') as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError('Expected 16k mono PCM16')
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32)/32768
    results = []
    for i, u in enumerate(meeting.utterances):
        if u.start >= horizon:
            break
        item = {'case_id': f'S01-{i:05d}', 'speaker': u.speaker, 'native_start': u.start,
                'native_end': u.end, 'reference': u.text, 'status': 'unreviewed', 'words': []}
        try:
            if not u.lexical or u.flagged:
                raise ValueError('Nonlexical or flagged reference requires manual review')
            words, removed = normalize_reference(u.text)
            first, last = max(0, round((u.start-.3)*16000)), min(len(samples), round((u.end+.3)*16000))
            audio = samples[first:last]
            audio = ((audio-audio.mean())/np.sqrt(audio.var()+1e-7)).reshape(1, -1).astype(np.float32)
            logits = session.run(None, {'input_values': audio})[0][0]
            item['words'] = word_intervals(logits, words, vocab, first/16000, last/16000)
            item['removed_nonlexical_annotations'] = removed
            item['status'] = 'alignment_proposal_needs_listening'
            item['flags'] = []
            if any(w['mean_token_posterior_not_calibrated_confidence'] < .1 for w in item['words']):
                item['flags'].append('low_emission_support_triage_only')
            if any(w['start'] < u.start-.02 or w['end'] > u.end+.02 for w in item['words']):
                item['flags'].append('extends_native_boundary')
        except ValueError as e:
            item['status'] = 'manual_alignment_needed'; item['reason'] = str(e)
        results.append(item)
        print(item['case_id'], item['status'], len(item['words']), flush=True)
    obj = {'version': VERSION, 'frame_stride_seconds': .02, 'human_verified': False,
           'microphone_identity_verified': False, 'gold_hard_count': None,
           'source_manifest': '../sources/pilot_source_manifest.json',
           'warning': 'Reference constrained CPU CTC proposals only. Overlapping mixture may align another speaker.',
           'triage_note': 'Emission <0.1 and boundary extension are unvalidated review flags, not acceptance criteria.',
           'rows': results}
    (output/'alignment_proposals.private.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
