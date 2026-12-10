"""Full-conversation ASR references, separate from attribution-only targets.

Unknown/clip-edge regions are masked symmetrically. Native utterance chunks
remain the reference assignment units for tcORC-WER; fillers follow the pinned
official CHiME-8/NOTSOFAR normalizer. This is a diagnostic protocol, not a gate.
"""
import importlib.util
from pathlib import Path
import sys

from audit_candidate_metadata import load_notsofar, IntervalUnion
from notsofar_expand import ROOT, SOURCES, get_plan
from evaluation_io import read, save, sha

VERSION = 'notsofar-full-conversation-masked-asr-reference-v1'
SOURCE = ROOT/'scorer_sources'


def normalizer():
    receipt = read(SOURCE/'source_manifest.json')
    for entry in receipt['files']:
        if sha(SOURCE/entry['path']) != entry['sha256']: raise ValueError('Pinned official normalizer changed')
    folder = SOURCE/'utils/text_norm_whisper_like'
    module_name = '_pinned_notsofar_text_norm'
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, folder/'__init__.py', submodule_search_locations=[str(folder)])
        module = importlib.util.module_from_spec(spec); sys.modules[module_name] = module; spec.loader.exec_module(module)
    return sys.modules[module_name].get_txt_norm('chime8')


def point_allowed(point, seconds, masks):
    return 0 <= point <= seconds and not any(a <= point <= b for a, b in masks)


def build_reference(plan, candidate_plan_path):
    """Same reference protocol for a separately versioned candidate cohort."""
    norm = normalizer(); meetings = {m.meeting_id: m for m in load_notsofar(SOURCES)}
    clips = {}
    for window in plan['windows']:
        meeting = meetings[window['meeting_id']]
        start, end = window['source_start'], window['source_end']; length = end-start
        ignored = []
        for u in meeting.utterances:
            if u.end <= start or u.start >= end: continue
            if u.start < start or u.end > end or u.flagged or not u.timed:
                ignored.append((max(0, u.start-start), min(length, u.end-start)))
        masks = IntervalUnion(ignored).intervals
        raw_path = SOURCES/'notsofar'/min(meeting.copies)
        raw_rows = read(raw_path)
        segments = []
        for native_index, u in enumerate(meeting.utterances):
            if u.start < start or u.end > end or u.flagged or not u.timed: continue
            raw = next(r for r in raw_rows if r['speaker_id'] == u.speaker and float(r['start_time']) == u.start
                       and float(r['end_time']) == u.end and r['text'] == u.text)
            chunk = []
            def flush():
                if not chunk: return
                text = norm(' '.join(w[0] for w in chunk))
                if text:
                    segments.append({'session_id': window['clip_id'], 'speaker': u.speaker, 'words': text,
                        'start_time': chunk[0][1]-start, 'end_time': chunk[-1][2]-start, 'source_native_index': native_index})
                chunk.clear()
            for word, left, right in raw['word_timing']:
                left, right = float(left), float(right)
                if point_allowed((left+right)/2-start, length, masks): chunk.append((word, left, right))
                else: flush()
            flush()
        clips[window['clip_id']] = {'split': window['split'], 'seconds': length, 'ignored_intervals': masks,
            'scored_seconds': length-IntervalUnion(masks).coverage(0, length), 'reference': segments,
            'reference_words': sum(len(s['words'].split()) for s in segments)}
    result = {'version': VERSION, 'candidate_plan_sha256': sha(candidate_plan_path), 'normalizer': 'official chime8',
        'normalizer_receipt_sha256': sha(SOURCE/'source_manifest.json'), 'collar_seconds': 5.,
        'reference_timing': 'native reference chunks with character-based pseudo timing; published words identify crop/mask membership',
        'hypothesis_timing': 'Meeteval character_based_points per normalized model segment, then identical mask by word midpoint',
        'scope': 'all scoreable conversation words, including non-attribution-target context; enrollment excluded',
        'official_asr_threshold': None, 'clips': clips}
    return result


def main():
    result = build_reference(get_plan(), ROOT/'plan.private.json')
    clips = result['clips']
    save(ROOT/'asr_reference.v1.private.json', result)
    print({split: sum(r['reference_words'] for r in clips.values() if r['split'] == split) for split in ('public_candidate', 'private_candidate')})


if __name__ == '__main__': main()
