"""Build speaker-disjoint candidate partitions after NOTSOFAR prioritization.

Selection uses source annotations only, never model errors or predictions.
"""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from audit_candidate_metadata import load_notsofar, reference_candidates, reference_pair, IntervalUnion
from notsofar_pilot import ROOT as PILOT, SOURCES, verified_plan, fetch_audio
from prepare_notsofar_pilot import build_dataset, label_candidate
from run_chime_soft_end_comparison import read, save, sha

ROOT = Path('.scratch/notsofar_expanded_20261110')


def first_window(meeting):
    unions, unknowns = {}, {}
    for speaker in meeting.attendees:
        others = [u for u in meeting.utterances if u.speaker != speaker]
        unions[speaker] = IntervalUnion(w for u in others for w in u.words)
        unknowns[speaker] = IntervalUnion((u.start, u.end) for u in others if not u.timed)
    for length in (60, 120):
        for start in range(0, int(meeting.duration-length)+1, length):
            eligible = {u.speaker for u in meeting.utterances
                        if label_candidate(u, unions[u.speaker], unknowns[u.speaker], start, start+length)[0] is not None}
            if eligible == set(meeting.attendees):
                return {'meeting_id': meeting.meeting_id, 'source_start': start, 'source_end': start+length,
                        'speakers': sorted(meeting.attendees), 'room': meeting.metadata['Room']}
    return None


def choose_rooms(candidates):
    rooms = defaultdict(list)
    for candidate in candidates: rooms[candidate['room']].append(candidate)
    pools = [sorted(rows, key=lambda r: r['meeting_id']) for _, rows in sorted(rooms.items())]
    # Only 4 rooms in each audited four-person profile; exact enumeration is small.
    if len(pools) != 4: raise ValueError('Audited room count changed; review selection design')
    return list(min(product(*pools), key=lambda group: (-len({s for r in group for s in r['speakers']}),
                                                       tuple(r['meeting_id'] for r in group))))


def prepare():
    pilot = verified_plan()
    scenario_path = PILOT/'expansion_scenario.private.json'; scenario = read(scenario_path)
    meetings = {m.meeting_id: m for m in load_notsofar(SOURCES)}
    windows = []
    for split, key in [('public_candidate', 'public_candidate_train_dev1_group'), ('private_candidate', 'private_candidate_eval_group')]:
        ids = scenario['splits'][key]['profiles']['four_speakers_only']['meeting_ids']
        candidates = [w for mid in ids if (w := first_window(meetings[mid])) is not None]
        chosen = choose_rooms(candidates)
        for i, row in enumerate(chosen): windows.append({**row, 'split': split, 'clip_id': f'nsf_{split}_{i:03d}'})
    public = {s for w in windows if w['split'] == 'public_candidate' for s in w['speakers']}
    private = {s for w in windows if w['split'] == 'private_candidate' for s in w['speakers']}
    if public & private: raise ValueError('Partition speaker leakage')
    all_speakers = public | private
    reserves = {mid for split in scenario['splits'].values() for mid in split['reserved_meeting_ids']}
    providers, pairs = {}, {}
    for mid in sorted(reserves):
        meeting = meetings[mid]; providers[mid] = set()
        for speaker in set(meeting.attendees) & all_speakers:
            pair = reference_pair(reference_candidates(meeting.utterances, speaker,
                IntervalUnion((u.start, u.end) for u in meeting.utterances if u.speaker != speaker)))
            if pair: pairs[(mid, speaker)] = pair; providers[mid].add(speaker)
    uncovered = set(all_speakers); reserve = []
    while uncovered:
        mid = min(providers, key=lambda mid: (-len(providers[mid] & uncovered), mid))
        if not providers[mid] & uncovered: raise ValueError('No enrollment coverage')
        reserve.append(mid); uncovered -= providers[mid]
    enrollment = []
    for speaker in sorted(all_speakers):
        mid = next(mid for mid in reserve if speaker in providers[mid])
        enrollment.append({'speaker': speaker, 'source_meeting': mid,
                           'intervals': [{'start': a, 'end': b, 'native_index': i} for a, b, i in pairs[(mid, speaker)]]})
    indexes = {s: read(SOURCES/f'notsofar_{s}_index.json') for s in ('train', 'dev', 'eval')}
    pilot_audio = {r['meeting_id']: r for r in read(PILOT/'audio_manifest.private.json')['files']}
    audio, source_paths = [], []
    for mid in sorted({w['meeting_id'] for w in windows} | set(reserve)):
        meeting = meetings[mid]; split, relative = min(meeting.copies).split('/', 1)
        folder = Path(relative).parent.as_posix()
        source_path = indexes[split]['folder']+'/'+folder+'/mc_plaza_0/ch0.wav'
        entry = next(r for r in indexes[split]['entries'] if r['path'] == source_path)
        local = pilot_audio[mid]['local_path'] if mid in pilot_audio else str(ROOT/'sources'/f'{mid}_ch0.wav')
        audio.append({'meeting_id': mid, 'source_split': split, 'source_path': source_path, 'bytes': entry['size'],
                      'sha256': entry['lfs']['oid'], 'local_path': local})
        source_paths.extend(SOURCES/'notsofar'/split/folder/name for name in ('gt_transcription.json', 'gt_meeting_metadata.json', 'devices.json'))
    source_paths += [scenario_path, SOURCES/'source_manifest.json', SOURCES/'notsofar_LICENSE.txt']
    plan = {'version': 'notsofar-four-speaker-expanded-candidates-v1', 'priority_user_confirmed': 'NOTSOFAR primary candidate, CHiME-6 auxiliary',
        'repo': pilot['repo'], 'revision': pilot['revision'], 'windows': windows, 'enrollment': enrollment,
        'reference_file_ids': {s: f'person_{i:03d}' for i, s in enumerate(sorted(all_speakers))},
        'enrollment_meetings_reserved_whole': reserve, 'audio': audio,
        'source_sha256': {str(p): sha(p) for p in source_paths},
        'selection': 'First full timed four-speaker 60s grid per meeting, else 120s; one meeting per room maximizing speaker coverage, lexicographic tie-break; no model outputs',
        'pilot_source_meetings_excluded_from_final_evaluation': pilot['pilot_source_meetings_excluded_from_final_evaluation'],
        'private_model_inference_permitted_in_this_phase': False, 'human_audio_verified': False, 'official_dataset_adopted': False,
        'speaker_counts': {'public_candidate': len(public), 'private_candidate': len(private)},
        'download_bytes_pinned_total': sum(r['bytes'] for r in audio),
        'download_bytes_not_in_existing_pilot': sum(r['bytes'] for r in audio if r['meeting_id'] not in pilot_audio)}
    ROOT.mkdir(parents=True, exist_ok=True); path = ROOT/'plan.private.json'
    if path.exists() and read(path) != plan: raise ValueError('Frozen expansion differs')
    save(path, plan)
    print('Frozen', len(windows), 'clips', plan['speaker_counts'], len(audio), 'source WAVs; new bytes', plan['download_bytes_not_in_existing_pilot'])


def get_plan():
    plan = read(ROOT/'plan.private.json')
    for path, expected in plan['source_sha256'].items():
        if sha(Path(path)) != expected: raise ValueError('Frozen expansion source changed')
    return plan


def build():
    plan = get_plan(); manifest = read(ROOT/'audio_manifest.private.json')
    for split in ('public_candidate', 'private_candidate'):
        windows = [w for w in plan['windows'] if w['split'] == split]
        people = {s for w in windows for s in w['speakers']}
        enrollment = [r for r in plan['enrollment'] if r['speaker'] in people]
        required = {w['meeting_id'] for w in windows} | {r['source_meeting'] for r in enrollment}
        subplan = {**plan, 'windows': windows, 'enrollment': enrollment}
        submanifest = {**manifest, 'files': [r for r in manifest['files'] if r['meeting_id'] in required]}
        build_dataset(subplan, submanifest, ROOT/'prepared'/split, ROOT/'plan.private.json',
                      version='notsofar-native-word-union-candidate-v1')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=['prepare', 'fetch', 'build'])
    args = parser.parse_args()
    if args.stage == 'prepare': prepare()
    elif args.stage == 'fetch':
        plan = get_plan(); plan['_plan_sha256'] = sha(ROOT/'plan.private.json'); fetch_audio(plan, ROOT/'audio_manifest.private.json')
    else: build()
