"""Bounded terminal-time prior for full-reference CTC Viterbi alignment.

The prior is charged once when leaving the final character, not once per
frame. All reference characters, blanks and repeated-letter rules survive.
This module does not clip, stretch or approve word annotations.
"""
import numpy as np

from chime_ctc_pilot import ctc_viterbi

VERSION = 'ctc-soft-terminal-prior-v1'


def make_prior(frame_ends, anchor_ends, cap=4.0, margin=.08, scale=.16, slope=2.0):
    ends = np.asarray(frame_ends, dtype=float)
    anchors = np.asarray(anchor_ends, dtype=float)
    if (not len(anchors) or not np.isfinite([cap, margin, scale, slope]).all()
            or not np.isfinite(anchors).all() or not np.isfinite(ends).all()
            or cap < 0 or margin < 0 or scale <= 0 or slope < 0):
        raise ValueError('Invalid terminal prior parameters')
    lower, upper = anchors.min()-margin, anchors.max()+margin
    distance = np.maximum(0, np.maximum(lower-ends, ends-upper))
    return -np.minimum(cap, slope*distance/scale)


def end_prior_viterbi(log_probs, target, prior, blank=0):
    values = np.asarray(log_probs)
    end_prior = np.asarray(prior, dtype=float)
    if (values.ndim != 2 or not len(values) or not target or blank in target
            or max(target) >= values.shape[1] or min(target) < 0
            or not np.isfinite(values).all() or end_prior.shape != (len(values),)
            or not np.isfinite(end_prior).all() or (end_prior > 0).any()):
        raise ValueError('Invalid emissions/reference/prior')
    labels = np.full(2*len(target)+1, blank, dtype=np.int64); labels[1::2] = target
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    previous = np.full(len(labels), -np.inf)
    previous[0], previous[1] = values[0, blank], values[0, target[0]]
    trace = np.zeros((len(values), len(labels)), dtype=np.int8)
    for t in range(1, len(values)):
        one = np.r_[-np.inf, previous[:-1]]
        one[-1] += end_prior[t-1]  # Last character ends on the preceding frame.
        two = np.r_[-np.inf, -np.inf, previous[:-2]]; two[~skip] = -np.inf
        choices = np.stack((previous, one, two))
        trace[t] = np.argmax(choices, axis=0)
        previous = choices.max(axis=0)+values[t, labels]
    token_finish = previous[-2]+end_prior[-1]
    state = len(labels)-1 if previous[-1] >= token_finish else len(labels)-2
    if not np.isfinite(previous[state]):
        raise ValueError('Reference cannot fit input frames')
    path = np.zeros(len(values), dtype=np.int64)
    for t in range(len(values)-1, -1, -1):
        path[t] = state
        if t: state -= int(trace[t, state])
    if state not in (0, 1): raise ValueError('Invalid CTC backtrack')
    return path


def words_from_path(log_probs, target, text, path, offset, clip_end):
    words, position = [], 0
    for word in text:
        positions = list(range(position, position+len(word)))
        frames = np.flatnonzero(np.isin(path, [2*p+1 for p in positions]))
        if not len(frames): raise ValueError('A reference word has no frames')
        support = [float(value) for p in positions
                   for value in log_probs[path == 2*p+1, target[p]]]
        start = max(offset, offset+.0125+int(frames[0])*.02-.01)
        end = min(clip_end, offset+.0125+int(frames[-1])*.02+.01)
        if end <= start: raise ValueError('Nonpositive CTC word interval')
        words.append({'word': word, 'start': start, 'end': end,
                      'mean_token_posterior_not_calibrated_confidence': float(np.exp(np.mean(support)))})
        position += len(word)+1
    return words


def path_acoustic_score(log_probs, target, path, blank=0):
    labels = np.full(2*len(target)+1, blank, dtype=np.int64); labels[1::2] = target
    return float(np.sum(log_probs[np.arange(len(path)), labels[path]], dtype=np.float64))


def align_with_end_prior(logits, words, vocab, offset, clip_end, anchor_ends, cap=4.0):
    reference = '|'.join(words)
    if not reference or any(char not in vocab for char in reference):
        raise ValueError('Unsupported fixed reference')
    target = [vocab[char] for char in reference]
    shifted = logits-logits.max(axis=-1, keepdims=True)
    log_probs = shifted-np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    frame_ends = np.minimum(clip_end, offset+.0225+np.arange(len(log_probs))*.02)
    prior = make_prior(frame_ends, anchor_ends, cap=cap)
    baseline = ctc_viterbi(log_probs, target, vocab['<pad>'])
    path = end_prior_viterbi(log_probs, target, prior, vocab['<pad>'])
    baseline_score = path_acoustic_score(log_probs, target, baseline, vocab['<pad>'])
    acoustic_score = path_acoustic_score(log_probs, target, path, vocab['<pad>'])
    loss = baseline_score-acoustic_score
    if loss < -1e-4 or loss > cap+1e-4:
        raise ValueError('Acoustic loss exceeds bounded terminal prior')
    last_token_frames = np.flatnonzero(path == 2*len(target)-1)
    return {'words': words_from_path(log_probs, target, words, path, offset, clip_end),
            'baseline_words': words_from_path(log_probs, target, words, baseline, offset, clip_end),
            'baseline_acoustic_log_score': baseline_score, 'acoustic_log_score': acoustic_score,
            'acoustic_log_score_loss': max(0.0, loss),
            'applied_terminal_log_prior': float(prior[last_token_frames[-1]]),
            'path_changed_frames': int(np.sum(path != baseline)), 'cap_nats': cap}
