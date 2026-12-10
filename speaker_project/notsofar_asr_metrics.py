"""Exact Meeteval metric adapters and a separately configurable ASR gate."""
import math


def eligibility(error_rate, threshold):
    if threshold is None: return {'status': 'not_configured', 'eligible': None}
    if not math.isfinite(threshold) or threshold < 0: raise ValueError('Invalid ASR threshold')
    if error_rate is None or not math.isfinite(error_rate) or error_rate < 0:
        return {'status': 'invalid_asr_result', 'eligible': False}
    return {'status': 'pass' if error_rate <= threshold else 'above_threshold', 'eligible': error_rate <= threshold}


def word_error_rates(reference, hypothesis, collar=5.):
    from meeteval.wer.wer.time_constrained_orc import time_constrained_orc_wer
    from meeteval.wer.wer.time_constrained import time_constrained_minimum_permutation_word_error_rate
    from dataclasses import asdict
    arguments = {'collar': collar, 'reference_pseudo_word_level_timing': 'character_based',
                 'hypothesis_pseudo_word_level_timing': 'none'}
    orc = time_constrained_orc_wer(reference, hypothesis, **arguments)
    cp = time_constrained_minimum_permutation_word_error_rate(reference, hypothesis, **arguments)
    def result(value):
        data = asdict(value)
        return {key: data[key] for key in ('errors', 'length', 'insertions', 'deletions', 'substitutions')} | {
            'error_rate': value.errors/value.length if value.length else None}
    return {'tcorcwer': result(orc), 'tcpwer': result(cp)}


def hypothesis_words(raw_segments, clip_id, offset, reference_info, normalize):
    from meeteval.io import SegLST
    from meeteval.wer.preprocess import split_words
    from notsofar_asr_reference import point_allowed
    segments = []
    for segment in raw_segments:
        text = normalize(segment['text'])
        if not text: continue
        segments.append({'session_id': clip_id, 'speaker': str(segment['speaker']), 'words': text,
            'start_time': segment['start']-offset, 'end_time': segment['end']-offset})
    words = split_words(SegLST(segments), word_level_timing_strategy='character_based_points')
    return [dict(w) for w in words if point_allowed(float(w['start_time']), reference_info['seconds'], reference_info['ignored_intervals'])]
