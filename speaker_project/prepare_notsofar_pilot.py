"""Convert published NOTSOFAR words to the shared pilot input/label schema."""
from collections import Counter
import json
from pathlib import Path
import shutil
import wave

import numpy as np

from audit_candidate_metadata import load_notsofar, IntervalUnion, classify
from notsofar_pilot import ROOT, SOURCES, verified_plan
from hard_tiers import TIERS
from run_chime_soft_end_comparison import read, save, sha

DATA = ROOT/'prepared'
VERSION = 'notsofar-native-utterance-word-union-pilot-v1'


def pcm(path):
    with wave.open(str(path), 'rb') as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
            raise ValueError('Expected pinned mono 16kHz PCM16 source')
        return handle.readframes(handle.getnframes())


def write_slice(raw, start, end, path, output_root=None):
    output_root = DATA if output_root is None else output_root
    first, last = round(start*16000), round(end*16000)
    if first < 0 or last > len(raw)//2 or last <= first: raise ValueError('Invalid source slice')
    samples = raw[first*2:last*2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed')); handle.writeframes(samples)
    values = np.frombuffer(samples, dtype='<i2').astype(np.float64)/32768
    return {'path': path.relative_to(output_root).as_posix(), 'sha256': sha(path),
            'source_start_sample': first, 'source_end_sample': last,
            'seconds': (last-first)/16000, 'rms_dbfs': float(20*np.log10(np.sqrt(np.mean(values**2))+1e-12)),
            'clipped_fraction': float(np.mean(np.abs(values) >= .999)), 'zero_fraction': float(np.mean(values == 0))}


def label_candidate(u, word_union, unknown_union, start, end):
    if u.start < start-1e-8 or u.end > end+1e-8: return None, 'clip_edge_context'
    if not u.lexical or u.flagged: return None, 'nonlexical_or_flagged'
    if not u.timed or unknown_union.coverage(u.start, u.end) > 1e-8: return None, 'unresolved_word_context'
    group = classify(u.end-u.start, word_union.coverage(u.start, u.end)/(u.end-u.start))
    if group == 'outside_duration_range': return None, group
    return group, None


def build_dataset(plan, manifest, output_root, plan_path, version=VERSION):
    DATA = output_root
    if manifest['plan_sha256'] != sha(plan_path): raise ValueError('Audio manifest from another plan')
    audio = {}
    for item in manifest['files']:
        if sha(Path(item['local_path'])) != item['sha256']: raise ValueError('Source audio changed')
        audio[item['meeting_id']] = pcm(item['local_path'])
    meetings = {m.meeting_id: m for m in load_notsofar(SOURCES)}
    DATA.mkdir(parents=True, exist_ok=True)
    enrollment = {}
    for row in plan['enrollment']:
        refs = []
        meeting = meetings[row['source_meeting']]
        others = IntervalUnion((u.start, u.end) for u in meeting.utterances if u.speaker != row['speaker'])
        if len({r['native_index'] for r in row['intervals']}) != 2: raise ValueError('References must use distinct native utterances')
        for i, interval in enumerate(row['intervals'], 1):
            if others.coverage(interval['start'], interval['end']) > 1e-8: raise ValueError('Enrollment overlaps another speaker annotation')
            u = meeting.utterances[interval['native_index']]
            if u.speaker != row['speaker'] or interval['start'] < u.start+.1-1e-8 or interval['end'] > u.end-.1+1e-8:
                raise ValueError('Enrollment source identity/margin differs')
            file_id = plan.get('reference_file_ids', {}).get(row['speaker'], row['speaker'])
            path = DATA/'references'/f"{file_id}_ref{i:02d}.wav"
            receipt = write_slice(audio[row['source_meeting']], interval['start'], interval['end'], path, DATA)
            refs.append({**receipt, 'source_meeting': row['source_meeting'], 'source_native_index': interval['native_index']})
        enrollment[row['speaker']] = refs
    input_rows, labels, exclusions = [], [], []
    counts = Counter()
    for window in plan['windows']:
        mid, start, end = window['meeting_id'], window['source_start'], window['source_end']
        meeting = meetings[mid]
        if mid in plan['enrollment_meetings_reserved_whole']: raise ValueError('Enrollment meeting scored')
        mapping = {person: chr(65+i) for i, person in enumerate(window['speakers'])}
        split = window.get('split', 'conversion_pilot')
        cid = window.get('clip_id', f'{mid}_pilot_{start:04d}_{end:04d}')
        receipt = write_slice(audio[mid], start, end, DATA/'audio'/f'{cid}.wav', DATA)
        target_inputs, target_labels, excluded = [], [], []
        for index, u in enumerate(meeting.utterances):
            if u.end <= start or u.start >= end: continue
            others = [v for v in meeting.utterances if v.speaker != u.speaker]
            words = IntervalUnion(w for v in others for w in v.words)
            unknown = IntervalUnion((v.start, v.end) for v in others if not v.timed)
            group, reason = label_candidate(u, words, unknown, start, end)
            sid = f'segment_{index:05d}'
            if reason:
                excluded.append({'segment_id': sid, 'source_native_index': index, 'reason': reason,
                    'source_start': u.start, 'source_end': u.end, 'text': u.text})
                counts['excluded_'+reason] += 1
                continue
            target_inputs.append({'segment_id': sid, 'start': u.start-start, 'end': u.end-start})
            target_labels.append({'segment_id': sid, 'speaker': mapping[u.speaker], 'global_speaker': u.speaker,
                'source_native_index': index, 'text': u.text, 'start': u.start-start, 'end': u.end-start,
                'duration': u.end-u.start, 'truncated': False, 'score_eligible': group == 'main_like',
                'position': 'context', 'other_speaker_word_overlap_fraction': words.coverage(u.start, u.end)/(u.end-u.start),
                'hard_tier_diagnostic': group if group in TIERS else None,
                'word_times': [[a-start, b-start] for a, b in u.words]})
            counts[group] += 1
        input_rows.append({'clip_id': cid, 'split': split, 'audio': receipt['path'], 'audio_sha256': receipt['sha256'],
            'registered_speakers': {mapping[s]: [{'path': r['path'], 'sha256': r['sha256']} for r in enrollment[s]] for s in window['speakers']},
            'segments': target_inputs})
        labels.append({'clip_id': cid, 'split': split, 'meeting': mid, 'event': 'natural_meeting',
            'dataset_version': version, 'review_status': 'automatic_candidate_not_human_verified',
            'source_start': start, 'source_end': end, 'utterances': target_labels, 'same_speaker_pairs': [],
            'excluded_context_utterances': excluded, 'speaker_mapping': mapping})
        exclusions.append({'clip_id': cid, 'excluded': excluded})
    for name, rows in [('inputs.jsonl', input_rows), ('labels.jsonl', labels)]:
        (DATA/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    save(DATA/'enrollment_manifest.private.json', enrollment)
    save(DATA/'dataset_manifest.json', {'dataset_version': version, 'plan_sha256': sha(plan_path),
        'source_revision': plan['revision'], 'clips': len(input_rows), 'source_meetings': len(audio),
        'unique_target_speakers': len(enrollment), 'counts': dict(counts),
        'hard_total': sum(counts[g] for g in TIERS), 'human_audio_verified': False, 'official_evaluation': False,
        'labels_sha256': sha(DATA/'labels.jsonl'), 'inputs_sha256': sha(DATA/'inputs.jsonl'),
        'continuous_audio_context_preserved': True, 'target_policy': 'Only full, timed, unflagged native utterances with resolved other-speaker word context; excluded context remains in audio',
        'pilot_source_meetings_excluded_from_final': plan['pilot_source_meetings_excluded_from_final_evaluation']})
    shutil.copyfile(SOURCES/'notsofar_LICENSE.txt', DATA/'LICENSE_NOTSOFAR.txt')
    (DATA/'ATTRIBUTION.md').write_text(f"NOTSOFAR, Microsoft. Source: https://huggingface.co/datasets/microsoft/NOTSOFAR\nPinned revision: {plan['revision']}\nCC BY 4.0; license in LICENSE_NOTSOFAR.txt.\nModifications: single-channel PCM slices, remapped speaker IDs, native-utterance targets and word-time-union diagnostics.\nUnverified conversion pilot; not an official leaderboard dataset.\n", encoding='utf-8')
    print(json.dumps(read(DATA/'dataset_manifest.json'), indent=2))


def main():
    build_dataset(verified_plan(), read(ROOT/'audio_manifest.private.json'), DATA, ROOT/'plan.private.json')


if __name__ == '__main__': main()
