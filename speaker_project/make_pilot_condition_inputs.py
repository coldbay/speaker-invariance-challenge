"""Versioned all-target condition packer, including short Hard utterances.

Keeps the legacy AMI/MOSS 0.8s target-selection protocol unchanged.
"""
import argparse
import json
from pathlib import Path

from boundary_control import pack_phase
from evaluation_io import save, sha, read_jsonl

PADS = (0., .5, 1., 1.5, 2., 2.5, 3., 3.5, 4.)
CONDITIONS = [f'pad{round(p*1000):04d}ms_fwd' for p in PADS] + ['pad0000ms_rev']

VERSION = 'registered-speaker-all-native-target-conditions-v1'


def jobs(rows):
    result = []
    for condition in CONDITIONS:
        pad = 0. if condition.endswith('_rev') else int(condition[3:7])/1000
        for row in rows:
            if not row['segments']: raise ValueError('No targets')
            if len({s['segment_id'] for s in row['segments']}) != len(row['segments']): raise ValueError('Duplicate target')
            result.append({'condition': condition, 'clip_id': row['clip_id'], 'context': 'full',
                'reference_order': sorted(row['registered_speakers'], reverse=condition.endswith('_rev')),
                'target_segment_ids': [s['segment_id'] for s in row['segments']], 'leading_silence_seconds': pad})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.data/'inputs.jsonl'); by_id = {r['clip_id']: r for r in rows}
    plan = {'version': VERSION, 'input_sha256': sha(args.data/'inputs.jsonl'), 'conditions': CONDITIONS,
            'reference_gap_seconds': .4, 'jobs': jobs(rows), 'labels_read': False}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan: raise ValueError('Plan changed')
    save(plan_path, plan)
    index = []
    for job in plan['jobs']:
        path = args.output/job['condition']/f"{job['clip_id']}.wav"
        info = pack_phase(job, by_id[job['clip_id']], args.data, path, .4)
        index.append({'version': VERSION, 'condition': job['condition'], 'clip_id': job['clip_id'],
            'audio': path.relative_to(args.output).as_posix(), 'input_wav_sha256': info['input_wav_sha256'],
            'enrollment_intervals': info['enrollment_intervals'], 'conversation_offset_seconds': info['clip_offset'],
            'targets': [dict(s, start=s['start']+info['clip_offset'], end=s['end']+info['clip_offset']) for s in info['public_targets']]})
    (args.output/'condition_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index), encoding='utf-8')
    print(len(index), 'inputs; each retains every declared target, including <0.8s')


if __name__ == '__main__': main()
