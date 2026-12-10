"""Pinned NOTSOFAR conversion pilot, with entire enrollment meetings reserved.

Train/dev1 only. No evaluation-group audio is used or final split chosen.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import Request, urlopen

from audit_candidate_metadata import load_notsofar, reference_candidates, reference_pair, IntervalUnion
from run_chime_soft_end_comparison import read, save, sha

ROOT = Path('.scratch/notsofar_pilot_20261110')
SOURCES = Path('.scratch/dataset_audit_20261106/sources')
RESERVE = Path('.scratch/dataset_audit_20261106/analysis/notsofar_enrollment_reserve_proposal.private.json')


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    source_manifest = read(SOURCES/'source_manifest.json')
    receipt = next(r for r in source_manifest['sources'] if r['dataset'] == 'microsoft/NOTSOFAR')
    # All annotations are small; verify before source selection, not only chosen rows.
    for entry in receipt['files']:
        if sha(SOURCES/entry['path']) != entry['sha256']: raise ValueError('Pinned annotation differs')
    meetings = load_notsofar(SOURCES); by_id = {m.meeting_id: m for m in meetings}
    reserved = set(read(RESERVE)['reserved_meeting_ids'])
    providers, pairs = {}, {}
    for meeting in meetings:
        if meeting.meeting_id not in reserved or 'eval' in meeting.splits: continue
        eligible = set()
        for speaker in meeting.attendees:
            others = IntervalUnion((u.start, u.end) for u in meeting.utterances if u.speaker != speaker)
            pair = reference_pair(reference_candidates(meeting.utterances, speaker, others))
            if pair: pairs[(meeting.meeting_id, speaker)] = pair; eligible.add(speaker)
        providers[meeting.meeting_id] = eligible
    candidates = [m for m in meetings if 'eval' not in m.splits and len(m.attendees) == 4
                  and m.meeting_id not in reserved and set(m.attendees) <= set.union(*providers.values())]
    selected, rooms = [], set()
    for meeting in sorted(candidates, key=lambda m: (m.metadata['Room'], m.meeting_id)):
        if meeting.metadata['Room'] in rooms: continue
        selected.append(meeting); rooms.add(meeting.metadata['Room'])
        if len(selected) == 2: break
    if len(selected) != 2: raise ValueError('Need two eligible rooms')
    uncovered = set(s for m in selected for s in m.attendees)
    enrollment_meetings = []
    while uncovered:
        mid = min(providers, key=lambda mid: (-len(providers[mid] & uncovered), mid))
        if not providers[mid] & uncovered: raise ValueError('Uncovered speakers')
        enrollment_meetings.append(mid); uncovered -= providers[mid]
    enrollment = []
    for speaker in sorted({s for m in selected for s in m.attendees}):
        mid = next(mid for mid in enrollment_meetings if speaker in providers[mid])
        enrollment.append({'speaker': speaker, 'source_meeting': mid,
                           'intervals': [{'start': a, 'end': b, 'native_index': i} for a, b, i in pairs[(mid, speaker)]]})
    windows = []
    for meeting in selected:
        found = None
        for length in (60, 120):
            for start in range(0, int(meeting.duration-length)+1, length):
                active = {u.speaker for u in meeting.utterances if u.end > start and u.start < start+length and u.lexical}
                if active == set(meeting.attendees): found = (start, start+length); break
            if found: break
        if not found: raise ValueError('No complete four-speaker grid window')
        windows.append({'meeting_id': meeting.meeting_id, 'source_start': found[0], 'source_end': found[1],
                        'speakers': sorted(meeting.attendees), 'room': meeting.metadata['Room']})
    ids = {m.meeting_id for m in selected} | set(enrollment_meetings)
    indexes = {s: read(SOURCES/f'notsofar_{s}_index.json') for s in ('train', 'dev')}
    audio = []
    annotation_paths = []
    for mid in sorted(ids):
        meeting = by_id[mid]
        copy = min(meeting.copies); split, relative = copy.split('/', 1)
        folder = str(Path(relative).parent).replace('\\', '/')
        path = indexes[split]['folder']+'/'+folder+'/mc_plaza_0/ch0.wav'
        entry = next(r for r in indexes[split]['entries'] if r['path'] == path)
        if 'lfs' not in entry: raise ValueError('Need content-addressed audio receipt')
        audio.append({'meeting_id': mid, 'source_split': split, 'source_path': path, 'bytes': entry['size'],
                      'sha256': entry['lfs']['oid'], 'local_path': str(ROOT/'sources'/f'{mid}_ch0.wav')})
        annotation_paths.extend(SOURCES/'notsofar'/split/folder/name for name in ('gt_transcription.json', 'gt_meeting_metadata.json', 'devices.json'))
    sources = [SOURCES/'source_manifest.json', RESERVE, SOURCES/'notsofar_LICENSE.txt'] + annotation_paths
    plan = {'version': 'notsofar-conversion-pilot-v1', 'repo': 'microsoft/NOTSOFAR', 'revision': receipt['revision'],
        'selection': 'First eligible four-speaker meeting per lexicographically sorted room, first two rooms; first complete four-speaker 60s grid, else 120s',
        'windows': windows, 'enrollment': enrollment, 'enrollment_meetings_reserved_whole': enrollment_meetings,
        'audio': audio, 'source_sha256': {str(p): sha(p) for p in sources},
        'pilot_source_meetings_excluded_from_final_evaluation': sorted(ids),
        'uses_eval_group_audio': False, 'human_audio_verified': False, 'official_dataset_adopted': False,
        'word_time_source': 'provided word_timing, no forced-alignment replacement',
        'download_bytes': sum(r['bytes'] for r in audio)}
    path = ROOT/'plan.private.json'
    if path.exists() and read(path) != plan: raise ValueError('Frozen pilot plan differs')
    save(path, plan)
    print('Frozen', len(windows), 'input meetings,', len(enrollment_meetings), 'enrollment-only meetings;', plan['download_bytes'], 'bytes')


def verified_plan():
    plan = read(ROOT/'plan.private.json')
    for path, expected in plan['source_sha256'].items():
        if sha(Path(path)) != expected: raise ValueError('Pinned source changed')
    return plan


def fetch_audio(plan, manifest_path):
    def one(entry):
        target = Path(entry['local_path']); target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == entry['bytes'] and sha(target) == entry['sha256']:
            return {**entry, 'verified': True}
        url = f"https://huggingface.co/datasets/{plan['repo']}/resolve/{plan['revision']}/{entry['source_path']}"
        partial = target.with_suffix('.partial')
        for attempt in range(3):
            try:
                count = 0
                with urlopen(Request(url, headers={'User-Agent': 'speaker-invariance-pilot/1'}), timeout=45) as response, partial.open('wb') as output:
                    while chunk := response.read(1048576):
                        count += len(chunk)
                        if count > entry['bytes']: raise ValueError('Audio exceeds pinned size')
                        output.write(chunk)
                if count != entry['bytes'] or sha(partial) != entry['sha256']: raise ValueError('Pinned audio content mismatch')
                partial.replace(target); print('Verified', entry['meeting_id'], count, flush=True)
                return {**entry, 'verified': True, 'url': url}
            except OSError:
                if attempt == 2: raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=3) as pool: receipts = list(pool.map(one, plan['audio']))
    save(manifest_path, {'plan_sha256': plan['_plan_sha256'], 'files': receipts})


def fetch():
    plan = verified_plan(); plan['_plan_sha256'] = sha(ROOT/'plan.private.json')
    fetch_audio(plan, ROOT/'audio_manifest.private.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=['prepare', 'fetch'])
    args = parser.parse_args(); {'prepare': prepare, 'fetch': fetch}[args.stage]()
