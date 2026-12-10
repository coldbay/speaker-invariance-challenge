"""Expand to every eligible four-person meeting in the frozen source cohorts.

Uses annotations only. Existing four-meeting candidates remain immutable.
Enrollment meetings and source speaker components are inherited, not retuned.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from audit_candidate_metadata import load_notsofar
from evaluation_io import read, read_jsonl, save, sha
from notsofar_expand import first_window, get_plan, ROOT as PREVIOUS
from notsofar_pilot import SOURCES, ROOT as PILOT, fetch_audio
from prepare_notsofar_pilot import build_dataset
from validate_notsofar_expanded import verify_conditions

ROOT = Path('.scratch/notsofar_meetings_v2_20261123')
VERSION = 'notsofar-four-speaker-all-eligible-meetings-v2'


def validate_split_plan(plan):
    scored = {w['meeting_id'] for w in plan['windows']}
    if len(scored) != len(plan['windows']): raise ValueError('Repeated source meeting')
    if scored & set(plan['enrollment_meetings_reserved_whole']): raise ValueError('Enrollment meeting scored')
    if scored & set(plan['pilot_source_meetings_excluded_from_final_evaluation']): raise ValueError('Pilot meeting scored')
    people = {split: {s for w in plan['windows'] if w['split'] == split for s in w['speakers']}
              for split in ('public_candidate', 'private_candidate')}
    if people['public_candidate'] & people['private_candidate']: raise ValueError('Cross-partition speakers')
    if set.union(*people.values()) != {r['speaker'] for r in plan['enrollment']}: raise ValueError('Enrollment coverage differs')
    for w in plan['windows']:
        if len(set(w['speakers'])) != 4 or w['source_end'] <= w['source_start']: raise ValueError('Invalid four-person window')
    return people


def prepare(root):
    old = get_plan(); scenario_path = PILOT/'expansion_scenario.private.json'; scenario = read(scenario_path)
    meetings = {m.meeting_id: m for m in load_notsofar(SOURCES)}
    windows = []; excluded = []
    for split, key in [('public_candidate', 'public_candidate_train_dev1_group'), ('private_candidate', 'private_candidate_eval_group')]:
        for mid in scenario['splits'][key]['profiles']['four_speakers_only']['meeting_ids']:
            window = first_window(meetings[mid])
            if window is None:
                excluded.append({'meeting_id': mid, 'reason': 'No 60s/120s grid with all four speakers scoreable'})
                continue
            windows.append({**window, 'split': split, 'clip_id': f'nsf_v2_{split}_{sum(w["split"] == split for w in windows):03d}'})
    old_audio = {r['meeting_id']: r for r in old['audio']}
    indexes = {s: read(SOURCES/f'notsofar_{s}_index.json') for s in ('train', 'dev', 'eval')}
    sources = [PREVIOUS/'plan.private.json', scenario_path, SOURCES/'source_manifest.json', SOURCES/'notsofar_LICENSE.txt']
    sources += [SOURCES/f'notsofar_{s}_index.json' for s in indexes]
    audio = []
    for mid in sorted({w['meeting_id'] for w in windows} | set(old['enrollment_meetings_reserved_whole'])):
        meeting = meetings[mid]; split, relative = min(meeting.copies).split('/', 1); folder = Path(relative).parent.as_posix()
        path = indexes[split]['folder']+'/'+folder+'/mc_plaza_0/ch0.wav'
        entry = next(r for r in indexes[split]['entries'] if r['path'] == path)
        local = old_audio[mid]['local_path'] if mid in old_audio else str(root/'sources'/f'{mid}_ch0.wav')
        audio.append({'meeting_id': mid, 'source_split': split, 'source_path': path, 'bytes': entry['size'],
                      'sha256': entry['lfs']['oid'], 'local_path': local})
        sources += [SOURCES/'notsofar'/split/folder/name for name in ('gt_transcription.json', 'gt_meeting_metadata.json', 'devices.json')]
    plan = {**{k:old[k] for k in ('repo', 'revision', 'enrollment', 'reference_file_ids',
             'enrollment_meetings_reserved_whole', 'pilot_source_meetings_excluded_from_final_evaluation')},
        'version': VERSION, 'windows': windows, 'excluded_meetings': excluded, 'audio': audio,
        'source_sha256': {str(path): sha(path) for path in sources},
        'selection': 'Every meeting in frozen four-person profile; first scoreable four-person 60s grid, else 120s; no model outputs',
        'private_model_inference_permitted_in_this_phase': False, 'official_dataset_adopted': False,
        'prior_candidate_plan_sha256': sha(PREVIOUS/'plan.private.json'), 'human_audio_verified': False,
        'new_download_bytes': sum(r['bytes'] for r in audio if r['meeting_id'] not in old_audio),
        'source_speaker_ceiling': 'Four-person source cohorts have only 8 public and 11 private people; more meetings do not add people.'}
    people = validate_split_plan(plan)
    # Both old windows and enrollment remain reproducible under this expansion.
    by_meeting = {w['meeting_id']: w for w in windows}
    for w in old['windows']:
        for key in ('source_start', 'source_end', 'speakers', 'split'):
            if by_meeting[w['meeting_id']][key] != w[key]: raise ValueError('Old selection changed')
    if root.exists(): raise FileExistsError('Use a new expansion root')
    root.mkdir(parents=True); save(root/'plan.private.json', plan)
    print('Plan:', {s: {'meetings': sum(w['split'] == s for w in windows), 'speakers': len(v)} for s,v in people.items()},
          'excluded', len(excluded), 'new bytes', plan['new_download_bytes'])


def verified(root):
    plan = read(root/'plan.private.json'); validate_split_plan(plan)
    for path, expected in plan['source_sha256'].items():
        if sha(Path(path)) != expected: raise ValueError('Source changed: '+path)
    return plan


def build(root, plan):
    if (root/'prepared').exists(): raise FileExistsError('Preserve built dataset')
    manifest = read(root/'audio_manifest.private.json')
    for split in ('public_candidate', 'private_candidate'):
        windows = [w for w in plan['windows'] if w['split'] == split]; people = {s for w in windows for s in w['speakers']}
        enrollment = [e for e in plan['enrollment'] if e['speaker'] in people]
        required = {w['meeting_id'] for w in windows} | {e['source_meeting'] for e in enrollment}
        build_dataset({**plan, 'windows': windows, 'enrollment': enrollment},
                      {**manifest, 'files': [r for r in manifest['files'] if r['meeting_id'] in required]},
                      root/'prepared'/split, root/'plan.private.json', version=VERSION)


def validate(root, plan):
    people = validate_split_plan(plan); result = {}
    for split in people:
        data, conditions = root/'prepared'/split, root/'conditions'/split
        result[split] = {**verify_conditions(data, conditions), 'unique_speakers': len(people[split])}
        if set(read(data/'enrollment_manifest.private.json')) != people[split]: raise ValueError('Reference partition differs')
    previous = read(PREVIOUS/'candidate_freeze.v1.private.json')
    for path, expected in previous['files'].items():
        if sha(PREVIOUS/path) != expected: raise ValueError('Previous frozen candidates changed')
    paths = [root/'plan.private.json', root/'audio_manifest.private.json', Path(__file__)]
    paths += [p for p in (root/'prepared').rglob('*') if p.is_file()]
    paths += [p for p in (root/'conditions').rglob('*.json*') if p.is_file()]
    receipt = {'version': VERSION, 'partitions': result, 'official_dataset_adopted': False,
               'private_model_inference_performed': False, 'source_plan_sha256': sha(root/'plan.private.json'),
               'previous_frozen_files_unchanged': len(previous['files']), 'files': {str(p): sha(p) for p in paths}}
    save(root/'validation_summary.private.json', receipt)
    print(__import__('json').dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('stage', choices=['prepare','fetch','build','conditions','validate','asr'])
    p.add_argument('--root', type=Path, default=ROOT); args = p.parse_args()
    if args.stage == 'prepare': prepare(args.root); return
    plan = verified(args.root)
    if args.stage == 'fetch':
        if shutil.disk_usage(args.root).free < plan['new_download_bytes']+4*1024**3: raise OSError('Keep headroom for conditions and data')
        plan['_plan_sha256'] = sha(args.root/'plan.private.json'); fetch_audio(plan, args.root/'audio_manifest.private.json')
    elif args.stage == 'build': build(args.root, plan)
    elif args.stage == 'conditions':
        if (args.root/'conditions').exists(): raise FileExistsError('Preserve earlier conditions')
        for split in ('public_candidate','private_candidate'):
            subprocess.run([sys.executable, 'speaker_project/make_pilot_condition_inputs.py', '--data', str(args.root/'prepared'/split),
                            '--output', str(args.root/'conditions'/split)], check=True)
    elif args.stage == 'asr':
        from notsofar_asr_reference import build_reference
        output = args.root/'asr_reference.v1.private.json'
        if output.exists(): raise FileExistsError('Preserve earlier ASR reference')
        result = build_reference(plan, args.root/'plan.private.json'); save(output, result)
        print({s: sum(r['reference_words'] for r in result['clips'].values() if r['split'] == s)
               for s in ('public_candidate','private_candidate')})
    else: validate(args.root, plan)


if __name__ == '__main__': main()
