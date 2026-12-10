"""Prepare a speaker-disjoint expansion scenario, without final adoption."""
from collections import Counter
from pathlib import Path

from audit_candidate_metadata import load_notsofar, connected_components
from notsofar_pilot import ROOT, SOURCES, RESERVE, verified_plan
from run_chime_soft_end_comparison import read, save, sha


def main():
    pilot = verified_plan(); meetings = load_notsofar(SOURCES)
    excluded = set(pilot['pilot_source_meetings_excluded_from_final_evaluation'])
    reserves = set(read(RESERVE)['reserved_meeting_ids'])
    audits_path = Path('.scratch/dataset_audit_20261106/analysis/notsofar_meeting_audits.private.json')
    audits = {r['meeting_id']: r for r in read(audits_path)}
    groups = connected_components(meetings)
    if len(groups) != 2: raise ValueError('Expected audited source speaker graph; re-evaluate split design')
    scenario = {'version': 'notsofar-expansion-scenario-v1-not-adopted', 'source_revision': pilot['revision'],
        'pilot_plan_sha256': sha(ROOT/'plan.private.json'), 'audit_sha256': sha(audits_path),
        'adopted': False, 'audio_downloaded_by_this_step': False,
        'warning': 'Public/private are operator-held selections from a publicly distributed corpus; original pretraining exposure is unknown.',
        'splits': {}}
    speaker_sets = {}
    for group in groups:
        splits = {s for m in group for s in m.splits}
        name = 'private_candidate_eval_group' if splits == {'eval'} else 'public_candidate_train_dev1_group'
        if name.startswith('public') and not splits <= {'train', 'dev'}: raise ValueError('Mixed source speaker group')
        eligible = [m for m in group if m.meeting_id not in reserves | excluded]
        speaker_sets[name] = {s for m in eligible for s in m.attendees}
        profiles = {}
        for profile, rows in [('all_speaker_counts', eligible), ('four_speakers_only', [m for m in eligible if len(m.attendees) == 4])]:
            profiles[profile] = {'meetings': len(rows), 'speakers': len({s for m in rows for s in m.attendees}),
                'rooms': len({m.metadata['Room'] for m in rows}),
                'source_word_timed_hard_candidates': sum(audits[m.meeting_id]['word_timed_native_candidates']['hard_all'] for m in rows),
                'meeting_ids': sorted(m.meeting_id for m in rows)}
        scenario['splits'][name] = {'profiles': profiles, 'speaker_count_distribution': dict(Counter(len(m.attendees) for m in eligible)),
            'reserved_meeting_ids': sorted(m.meeting_id for m in group if m.meeting_id in reserves),
            'speakers': sorted(speaker_sets[name])}
    if set.intersection(*speaker_sets.values()): raise ValueError('Speaker overlap between proposed groups')
    save(ROOT/'expansion_scenario.private.json', scenario)
    print(__import__('json').dumps({name: {p: {k: v for k, v in r.items() if k != 'meeting_ids'} for p, r in s['profiles'].items()}
                                 for name, s in scenario['splits'].items()}, indent=2))


if __name__ == '__main__': main()
