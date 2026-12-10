"""Compare CHiME derived segments on fixed native utterances, never as gold words.

Detailed IDs/texts belong only in ignored local output. Folder names in the
derived repository are not the original CHiME-6 evaluation split.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_candidate_metadata import IntervalUnion, classify, load_chime, seconds
from hard_tiers import TIERS

VERSION = 'chime-falign-audit-v1-fixed-native-utterances'


def load_falign(root):
    sessions = {}
    for path in sorted(root.glob('*/*.json')):
        mid = path.stem
        if mid in sessions:
            raise ValueError('Repeated derived session: '+mid)
        rows, quality = [], Counter()
        for index, row in enumerate(json.loads(path.read_text(encoding='utf-8'))):
            quality['raw_rows'] += 1
            try:
                left, right = seconds(row['start_time']), seconds(row['end_time'])
                if right == left:
                    quality['zero_duration_rows_excluded'] += 1
                if row['session_id'] != mid or not row['speaker'] or left < 0 or right <= left:
                    raise ValueError('Invalid derived identity or timing')
            except (KeyError, TypeError, ValueError):
                quality['invalid_rows'] += 1
                continue
            quality['placeholder_rows'] += row.get('words') == 'placeholder'
            quality['rows_with_word_timing_field'] += 'word_timing' in row
            rows.append({'start': left, 'end': right, 'speaker': row['speaker'], 'row': index})
        sessions[mid] = {'split': path.parent.name, 'rows': rows, 'quality': quality}
    return sessions


def compare_session(meeting, derived):
    people = set(meeting.attendees)
    if {r['speaker'] for r in derived['rows']} - people:
        raise ValueError('Unrecognized derived speakers')
    original_others = {s: IntervalUnion((u.start, u.end) for u in meeting.utterances
                                       if u.speaker != s) for s in people}
    derived_others = {s: IntervalUnion((r['start'], r['end']) for r in derived['rows']
                                      if r['speaker'] != s) for s in people}
    original_own = {s: IntervalUnion((u.start, u.end) for u in meeting.utterances
                                    if u.speaker == s) for s in people}
    derived_own = {s: IntervalUnion((r['start'], r['end']) for r in derived['rows']
                                   if r['speaker'] == s) for s in people}
    counters, transitions, cases = Counter(), Counter(), []
    native_duration = derived_duration = derived_outside = 0.0
    for r in derived['rows']:
        duration = r['end']-r['start']
        derived_duration += duration
        uncovered = max(0, duration-original_own[r['speaker']].coverage(r['start'], r['end']))
        derived_outside += uncovered
        counters['derived_rows_outside_native_own_gt_20ms'] += uncovered > .02000001
    for index, u in enumerate(meeting.utterances):
        counters['native_valid_rows'] += 1
        if not u.lexical or u.flagged:
            counters['excluded_text_or_flag'] += 1
            continue
        duration = u.end-u.start
        native_duration += duration
        old = original_others[u.speaker].coverage(u.start, u.end)/duration
        new = derived_others[u.speaker].coverage(u.start, u.end)/duration
        own = derived_own[u.speaker].coverage(u.start, u.end)/duration
        before, after = classify(duration, old), classify(duration, new)
        transitions[before+' -> '+after] += 1
        counters['eligible_text_rows'] += 1
        counters['native_segment_proxy_hard'] += before in TIERS
        counters['derived_segment_proxy_hard'] += after in TIERS
        counters['proxy_tier_changed'] += before != after
        counters['proxy_hard_membership_changed'] += (before in TIERS) != (after in TIERS)
        counters['derived_own_coverage_zero'] += own < 1e-8
        counters['derived_own_coverage_lt_half'] += own < .5
        counters['near_5pct_derived_proxy'] += abs(new-.05) <= .02
        counters['near_30pct_derived_proxy'] += abs(new-.3) <= .02
        cases.append({'case_id': f'{meeting.meeting_id}-{index:05d}', 'session': meeting.meeting_id,
                      'native_sorted_row': index, 'speaker': u.speaker, 'start': u.start,
                      'end': u.end, 'duration': duration, 'text': u.text,
                      'original_segment_overlap': old, 'falign_segment_overlap': new,
                      'falign_own_coverage': own, 'original_proxy_tier': before,
                      'falign_proxy_tier': after, 'status': 'unreviewed_not_word_gold'})
    return {'session': meeting.meeting_id, 'original_split': meeting.splits[0],
            'derived_folder': derived['split'], 'derived_quality': dict(derived['quality']),
            'counts': dict(counters), 'transitions': dict(transitions),
            'derived_interval_seconds_sum_not_union': derived_duration,
            'derived_seconds_outside_native_own_sum': derived_outside,
            'eligible_native_interval_seconds_sum_not_union': native_duration}, cases


def select_review(cases, n_each=4):
    """Deterministic diagnostic sample, not an evaluation-set selection rule."""
    selected, seen, session_use = [], set(), Counter()
    rules = [
        ('proxy_hard_membership_change', lambda c: (c['original_proxy_tier'] in TIERS) !=
                                                   (c['falign_proxy_tier'] in TIERS)),
        ('short_utterance', lambda c: .3 <= c['duration'] < .8),
        ('low_own_coverage', lambda c: c['falign_own_coverage'] < .5),
        ('near_overlap_boundary', lambda c: min(abs(c['falign_segment_overlap']-.05),
                                               abs(c['falign_segment_overlap']-.3)) <= .02),
        ('other_proxy_tier_change', lambda c: c['original_proxy_tier'] != c['falign_proxy_tier']),
        ('stable_control', lambda c: .8 <= c['duration'] <= 8 and
                                    c['original_proxy_tier'] == c['falign_proxy_tier']),
    ]
    for reason, predicate in rules:
        for _ in range(n_each):
            candidates = [c for c in cases if c['case_id'] not in seen and predicate(c)]
            if not candidates:
                break
            c = min(candidates, key=lambda x: (session_use[x['session']], x['session'], x['start'], x['case_id']))
            selected.append(dict(c, selection_reason=reason))
            seen.add(c['case_id'])
            session_use[c['session']] += 1
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=Path('.scratch/dataset_audit_20261106/sources'))
    parser.add_argument('--derived', type=Path, default=Path('.scratch/chime6_alignment_20261109/sources/falign'))
    parser.add_argument('--output', type=Path, default=Path('.scratch/chime6_alignment_20261109/analysis'))
    args = parser.parse_args()
    meetings, derived = load_chime(args.original), load_falign(args.derived)
    if {m.meeting_id for m in meetings} != set(derived):
        raise ValueError('Original/derived sessions differ')
    audits, cases = [], []
    for meeting in meetings:
        audit, rows = compare_session(meeting, derived[meeting.meeting_id])
        audits.append(audit)
        cases.extend(rows)
    totals, quality, transitions = Counter(), Counter(), Counter()
    for a in audits:
        totals.update(a['counts']); quality.update(a['derived_quality']); transitions.update(a['transitions'])
    summary = {'version': VERSION, 'sessions': len(audits), 'counts': dict(totals),
               'derived_quality': dict(quality), 'proxy_tier_transitions': dict(transitions),
               'sessions_with_reassigned_folder': sum(a['original_split'] != a['derived_folder'] for a in audits),
               'exact_word_hard_count': None,
               'warning': 'Both overlap measures use segments, not word-time gold. Original utterances are fixed.',
               'review_selection': '6 diagnostic strata; 4 distinct items each, not population estimates'}
    # S01 first five minutes can be obtained with one small HTTP range request.
    pilot = select_review([c for c in cases if c['session'] == 'S01' and c['start'] >= 1 and c['end'] <= 300], 2)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, obj in [('summary.json', summary), ('sessions.private.json', audits),
                      ('cases.private.json', cases), ('review_queue.private.json', select_review(cases)),
                      ('pilot_queue.private.json', pilot)]:
        (args.output/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('pilot cases', len(pilot))


if __name__ == '__main__':
    main()
