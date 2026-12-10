"""Annotation-only dataset feasibility audit; does not change the official scorer.

Native source utterances are counted, not AMI dialogue acts. CHiME's segment
overlap proxy is explicitly separate from NOTSOFAR's word-time overlap.
Per-window enrollment feasibility is not a jointly feasible final selection.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

from hard_tiers import tier, TIERS


VERSION = 'candidate-metadata-audit-v1-native-utterances'
EPS = 1e-8


class IntervalUnion:
    """Union duration queries, including gaps and overlapping speakers."""
    def __init__(self, intervals):
        self.intervals = []
        for start, end in sorted(intervals):
            if end <= start:
                continue
            if self.intervals and start <= self.intervals[-1][1]+EPS:
                self.intervals[-1] = (self.intervals[-1][0], max(end, self.intervals[-1][1]))
            else:
                self.intervals.append((start, end))
        self.starts = [start for start, _ in self.intervals]
        self.prefix = [0.0]
        for start, end in self.intervals:
            self.prefix.append(self.prefix[-1]+end-start)

    def before(self, instant):
        i = bisect_right(self.starts, instant)-1
        if i < 0:
            return 0.0
        start, end = self.intervals[i]
        return self.prefix[i]+max(0.0, min(instant, end)-start)

    def coverage(self, start, end):
        return max(0.0, self.before(end)-self.before(start))

    def gaps(self, start, end):
        cursor = start
        i = max(0, bisect_right(self.starts, start)-1)
        for left, right in self.intervals[i:]:
            if right <= cursor:
                continue
            if left >= end:
                break
            if left > cursor:
                yield cursor, min(left, end)
            cursor = max(cursor, right)
            if cursor >= end:
                return
        if cursor < end:
            yield cursor, end


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    words: list = field(default_factory=list)
    timed: bool = False
    lexical: bool = True
    flagged: bool = False


@dataclass
class Meeting:
    dataset: str
    meeting_id: str
    splits: list
    duration: float
    utterances: list
    attendees: list
    metadata: dict
    quality: Counter = field(default_factory=Counter)
    copies: list = field(default_factory=list)


def seconds(value):
    if isinstance(value, str) and ':' in value:
        hours, minutes, sec = value.split(':')
        value = float(hours)*3600+float(minutes)*60+float(sec)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Non-finite timestamp')
    return result


def lexical(text):
    plain = re.sub(r'<[^>]*>|\[[^\]]*\]', ' ', text)
    return bool(re.search(r'\w', plain))


def parse_utterance(row, dataset, quality):
    try:
        start, end = seconds(row['start_time']), seconds(row['end_time'])
        speaker = row.get('speaker_id') if dataset == 'notsofar' else row.get('speaker')
        text = str(row.get('text' if dataset == 'notsofar' else 'words', ''))
        if not speaker or start < 0 or end <= start:
            raise ValueError('Invalid identity or interval')
    except (KeyError, ValueError, TypeError):
        quality['invalid_utterances'] += 1
        return None
    words, bad = [], False
    for word in row.get('word_timing', []):
        try:
            token, left, right = word
            left, right = seconds(left), seconds(right)
            if left < 0 or right < left or left < start-.15 or right > end+.15:
                raise ValueError('Invalid word timing')
            if right == left:
                # The legacy time-union definition gives these zero coverage.
                quality['zero_duration_alignment_words'] += 1
                continue
            if lexical(str(token)):
                words.append((left, right))
        except (ValueError, TypeError):
            quality['invalid_word_entries'] += 1
            bad = True
    is_lexical = lexical(text)
    flagged = bool(re.search(r'<(?:UNKNOWN|ISSUE|BA)\s*/?>', text, re.I))
    timed = bool(words) and not bad
    quality['utterances_with_word_times' if timed else 'utterances_without_word_times'] += 1
    quality['flagged_utterances'] += flagged
    quality['nonlexical_utterances'] += not is_lexical
    if bad:
        words = []  # An invalid row must not silently contribute partial timing.
    return Utterance(start, end, str(speaker), text, words, timed, is_lexical, flagged)


def parse_rows(rows, dataset, quality):
    result, seen = [], set()
    quality['raw_rows'] += len(rows)
    for row in rows:
        u = parse_utterance(row, dataset, quality)
        if u is None:
            continue
        key = (u.start, u.end, u.speaker, u.text, tuple(u.words))
        if key in seen:
            quality['duplicate_rows_removed'] += 1
            continue
        seen.add(key)
        result.append(u)
    return sorted(result, key=lambda u: (u.start, u.end, u.speaker))


def load_notsofar(root):
    meetings = {}
    for path in sorted((root/'notsofar').rglob('gt_transcription.json')):
        relative = path.relative_to(root/'notsofar')
        split = relative.parts[0]
        meta = json.loads(path.with_name('gt_meeting_metadata.json').read_text(encoding='utf-8'))
        mid = meta['meeting_id']
        rows = json.loads(path.read_text(encoding='utf-8'))
        quality = Counter()
        utterances = parse_rows(rows, 'notsofar', quality)
        digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if mid in meetings:
            previous = meetings[mid]
            if previous.metadata['_transcript_digest'] != digest:
                raise ValueError('Conflicting transcripts for duplicated meeting '+mid)
            previous.splits.append(split)
            previous.copies.append(relative.as_posix())
            continue
        meta['_transcript_digest'] = digest
        duration = float(meta.get('MeetingDurationSec') or max(u.end for u in utterances))
        meetings[mid] = Meeting('notsofar', mid, [split], duration, utterances,
                               list(meta.get('ParticipantAliases', [])), meta, quality,
                               [relative.as_posix()])
    return list(meetings.values())


def load_chime(root):
    meetings = []
    with tarfile.open(root/'chime6_CHiME6_transcriptions.tar.gz', 'r:gz') as archive:
        for member in sorted(archive.getmembers(), key=lambda item: item.name):
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            rows = json.load(archive.extractfile(member))
            quality = Counter()
            utterances = parse_rows(rows, 'chime6', quality)
            mid = Path(member.name).stem
            if any(row.get('session_id') != mid for row in rows):
                raise ValueError('CHiME session identity mismatch')
            meetings.append(Meeting('chime6', mid, [Path(member.name).parts[-2]],
                                    max(u.end for u in utterances), utterances,
                                    sorted({u.speaker for u in utterances}),
                                    {'duration_kind': 'last_annotation_end_not_audio_header'},
                                    quality, [member.name]))
    return meetings


def connected_components(meetings):
    """Bipartite meeting/person connectivity, not a count of IID samples."""
    parent = list(range(len(meetings)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    people = {}
    for i, meeting in enumerate(meetings):
        speakers = set(meeting.attendees) | {u.speaker for u in meeting.utterances}
        for speaker in speakers:
            key = (meeting.dataset, speaker)
            if key in people:
                parent[find(i)] = find(people[key])
            people[key] = i
    groups = defaultdict(list)
    for i, meeting in enumerate(meetings):
        groups[find(i)].append(meeting)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0].meeting_id))


def reference_pair(candidates, avoid=None):
    """Two disjoint 3-second references from different native utterances."""
    earliest = []
    for start, end, row_id in sorted(candidates, key=lambda c: (c[1], c[0], c[2])):
        if avoid and start < avoid[1]-EPS and end > avoid[0]+EPS:
            continue
        for previous in earliest:
            if previous[2] != row_id and previous[1] <= start+EPS:
                return [previous, (start, end, row_id)]
        # Two earliest-finishing candidates from distinct source utterances
        # suffice, even when a long utterance has candidates at both ends.
        if not any(item[2] == row_id for item in earliest):
            earliest = sorted(earliest+[(start, end, row_id)], key=lambda c: c[1])[:2]
    return []


def reference_candidates(utterances, speaker, others, reference_seconds=3.0, margin=.1):
    result = []
    for i, u in enumerate(utterances):
        if u.speaker != speaker or not u.lexical or u.flagged:
            continue
        for start, end in others.gaps(u.start+margin, u.end-margin):
            if end-start+EPS < reference_seconds:
                continue
            result.append((start, start+reference_seconds, i))
            if end-start > reference_seconds+EPS:
                result.append((end-reference_seconds, end, i))
    return result


def classify(duration, fraction):
    # Reuse existing tier boundaries without changing the official evaluator.
    u = {'start': 0, 'end': duration, 'truncated': False,
         'score_eligible': .8 <= duration <= 15 and fraction <= .05,
         'other_speaker_word_overlap_fraction': fraction}
    group = tier(u)
    return group or ('main_like' if u['score_eligible'] else 'outside_duration_range')


def audit_meeting(meeting, lengths=(60, 180, 300)):
    utterances = meeting.utterances
    speakers = sorted(set(meeting.attendees) | {u.speaker for u in utterances})
    segment_indices, word_indices, unknown_indices, references = {}, {}, {}, {}
    for speaker in speakers:
        others = [u for u in utterances if u.speaker != speaker]
        segment_indices[speaker] = IntervalUnion((u.start, u.end) for u in others)
        word_indices[speaker] = IntervalUnion(word for u in others for word in u.words)
        unknown_indices[speaker] = IntervalUnion((u.start, u.end) for u in others if not u.timed)
        references[speaker] = reference_candidates(utterances, speaker, segment_indices[speaker])
    word_counts, proxy_counts, labels = Counter(), Counter(), []
    for u in utterances:
        duration = u.end-u.start
        if not u.lexical or u.flagged:
            word_counts['excluded_text_or_flag'] += 1
            proxy_counts['excluded_text_or_flag'] += 1
            labels.append(None)
            continue
        fraction = segment_indices[u.speaker].coverage(u.start, u.end)/duration
        proxy_counts[classify(duration, fraction)] += 1
        if not u.timed or unknown_indices[u.speaker].coverage(u.start, u.end) > EPS:
            word_counts['unresolved_word_timing'] += 1
            labels.append(None)
        else:
            fraction = word_indices[u.speaker].coverage(u.start, u.end)/duration
            label = classify(duration, fraction)
            word_counts[label] += 1
            labels.append(label)
    for counts in (word_counts, proxy_counts):
        counts['hard_all'] = sum(counts[group] for group in TIERS)
    available = [speaker for speaker in speakers if reference_pair(references[speaker])]
    windows = {}
    for length in lengths:
        stats = Counter()
        for index in range(int((meeting.duration+EPS)//length)):
            start, end = index*length, (index+1)*length
            active = {u.speaker for u in utterances if u.end > start and u.start < end}
            if len(active) < 2:
                continue
            stats['grid_windows_with_2plus_speakers'] += 1
            stats[f'grid_{len(active)}_speaker_windows'] += 1
            hard_inside = sum(label in TIERS and u.start >= start-EPS and u.end <= end+EPS
                              for u, label in zip(utterances, labels))
            stats['word_timed_hard_in_all_grid_windows'] += hard_inside
            if not all(reference_pair(references[speaker], (start, end)) for speaker in active):
                stats['failed_outside_window_enrollment'] += 1
                continue
            stats['individually_feasible_windows'] += 1
            stats[f'feasible_{len(active)}_speaker_windows'] += 1
            stats['word_timed_hard_in_individually_feasible_windows'] += hard_inside
        windows[str(length)] = dict(stats)
    return {
        'meeting_id': meeting.meeting_id, 'splits': sorted(meeting.splits),
        'duration_seconds': meeting.duration, 'speaker_count': len(speakers),
        'native_utterances': len(utterances), 'word_timed_native_candidates': dict(word_counts),
        'segment_overlap_proxy': dict(proxy_counts),
        'speaker_meeting_pairs': len(speakers),
        'pairs_with_two_reference_candidates': len(available),
        'all_speakers_have_two_reference_candidates': len(available) == len(speakers),
        'reference_candidate_native_utterances': sum(len({c[2] for c in items}) for items in references.values()),
        'window_feasibility': windows, 'quality': dict(meeting.quality),
    }


def reserved_meeting_plan(meetings, audits):
    """Feasible metadata-only alternative: entire meetings reserved for enrollment.

    Both references for a person must be available in a single reserved meeting.
    Greedy coverage uses no model scores. The plan is a proposal, not a final split.
    """
    by_id = {meeting.meeting_id: meeting for meeting in meetings}
    audit_by_id = {audit['meeting_id']: audit for audit in audits}
    provides = {}
    for meeting in meetings:
        speakers = set(meeting.attendees) | {u.speaker for u in meeting.utterances}
        eligible = set()
        for speaker in speakers:
            others = IntervalUnion((u.start, u.end) for u in meeting.utterances if u.speaker != speaker)
            candidates = reference_candidates(meeting.utterances, speaker, others)
            if reference_pair(candidates):
                eligible.add(speaker)
        provides[meeting.meeting_id] = eligible
    reserved, retained, unresolved, components = [], [], set(), []
    for group in connected_components(meetings):
        people = {s for m in group for s in set(m.attendees) | {u.speaker for u in m.utterances}}
        uncovered, selected = set(people), []
        available = {m.meeting_id for m in group}
        while uncovered:
            ranked = sorted(available, key=lambda mid: (-len(provides[mid] & uncovered), mid))
            if not ranked or not (provides[ranked[0]] & uncovered):
                break
            mid = ranked[0]
            selected.append(mid)
            available.remove(mid)
            uncovered -= provides[mid]
        covered = people-uncovered
        kept = [m.meeting_id for m in group if m.meeting_id not in selected
                and (set(m.attendees) | {u.speaker for u in m.utterances}) <= covered]
        reserved.extend(selected)
        retained.extend(kept)
        unresolved.update(uncovered)
        components.append({'source_meetings': len(group), 'source_speakers': len(people),
                           'reserved_meetings': len(selected), 'retained_meetings': len(kept),
                           'uncovered_speakers': len(uncovered)})
    windows = defaultdict(Counter)
    for mid in retained:
        for length, counts in audit_by_id[mid]['window_feasibility'].items():
            windows[length].update({key: value for key, value in counts.items()
                                    if key.startswith('grid_') or key == 'word_timed_hard_in_all_grid_windows'})
    summary = {
        'policy': 'greedy whole-meeting enrollment reserve; two refs per person from one source meeting',
        'reserved_meetings': len(reserved), 'retained_meetings': len(retained),
        'uncovered_speakers': len(unresolved), 'components': components,
        'retained_unique_speakers': len({s for mid in retained for s in
                                        set(by_id[mid].attendees) | {u.speaker for u in by_id[mid].utterances}}),
        'retained_word_timed_hard_candidates': sum(audit_by_id[mid]['word_timed_native_candidates']['hard_all']
                                                  for mid in retained),
        'retained_segment_proxy_hard_candidates': sum(audit_by_id[mid]['segment_overlap_proxy']['hard_all']
                                                     for mid in retained),
        'jointly_enrollment_feasible_grid_windows': {length: dict(counts) for length, counts in windows.items()},
    }
    private = {'reserved_meeting_ids': sorted(reserved), 'retained_meeting_ids': sorted(retained),
               'uncovered_speaker_ids': sorted(unresolved)}
    return summary, private


def summarize(meetings, audits):
    people = {speaker for m in meetings for speaker in set(m.attendees) | {u.speaker for u in m.utterances}}
    groups = connected_components(meetings)
    word, proxy, quality = Counter(), Counter(), Counter()
    windows = defaultdict(Counter)
    for audit in audits:
        word.update(audit['word_timed_native_candidates'])
        proxy.update(audit['segment_overlap_proxy'])
        quality.update(audit['quality'])
        for length, counts in audit['window_feasibility'].items():
            windows[length].update(counts)
    split_people = defaultdict(set)
    for m in meetings:
        for split in m.splits:
            split_people[split].update(m.attendees)
            split_people[split].update(u.speaker for u in m.utterances)
    split_counts = {split: {'meetings': sum(split in m.splits for m in meetings), 'speakers': len(p)}
                    for split, p in sorted(split_people.items())}
    intersections = {f'{a}__{b}': len(split_people[a] & split_people[b])
                     for a in sorted(split_people) for b in sorted(split_people) if a < b}
    duration = sum(m.duration for m in meetings)
    return {
        'unique_meetings': len(meetings), 'unique_speakers': len(people),
        'meeting_duration_hours': duration/3600,
        'duration_basis': 'metadata' if meetings[0].dataset == 'notsofar' else 'last_annotation_end_lower_bound',
        'source_copies': sum(len(m.copies) for m in meetings),
        'native_utterances': sum(len(m.utterances) for m in meetings),
        'meeting_speaker_count_distribution': dict(sorted(Counter(a['speaker_count'] for a in audits).items())),
        'speaker_connected_meeting_groups': len(groups),
        'connected_group_meeting_sizes': [len(g) for g in groups],
        'split_counts': split_counts, 'cross_split_speaker_intersections': intersections,
        'word_timed_native_candidates': dict(word), 'segment_overlap_proxy': dict(proxy),
        'speaker_meeting_pairs': sum(a['speaker_meeting_pairs'] for a in audits),
        'pairs_with_two_reference_candidates': sum(a['pairs_with_two_reference_candidates'] for a in audits),
        'meetings_with_all_speaker_reference_pairs': sum(a['all_speakers_have_two_reference_candidates'] for a in audits),
        'reference_candidate_native_utterances': sum(a['reference_candidate_native_utterances'] for a in audits),
        'window_feasibility': {length: dict(counts) for length, counts in windows.items()},
        'quality': dict(quality),
    }


def audio_index_inventory(root):
    """Check published file existence/sizes without downloading audio headers."""
    result = {}
    for split in ('train', 'dev', 'eval'):
        index = json.loads((root/f'notsofar_{split}_index.json').read_text(encoding='utf-8'))
        files = [entry for entry in index['entries'] if entry['type'] == 'file']
        folders = {entry['path'].rsplit('/', 1)[0] for entry in files
                   if entry['path'].endswith('/gt_transcription.json')}
        by_path = {entry['path']: entry for entry in files}
        channel = 'mc_plaza_0/ch0.wav'
        present = [by_path[folder+'/'+channel] for folder in folders if folder+'/'+channel in by_path]
        result[split] = {'meeting_folders': len(folders), 'common_far_field_channel': channel,
                         'meetings_with_channel': len(present),
                         'channel_total_download_bytes': sum(entry['size'] for entry in present),
                         'close_talk_file_count': sum('/close_talk/' in entry['path']
                                                      and entry['path'].endswith('.wav') for entry in files)}
    return result


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def render_report(result):
    n, c = result['datasets']['notsofar'], result['datasets']['chime6']
    lines = [
        '# 전사·메타데이터 실측 집계', '',
        '2026-11-06 · 운영자용 후보 실사 · `'+VERSION+'`', '',
        '**NOTSOFAR는 등록 전용 회의를 따로 확보하는 방식, CHiME-6는 긴 세션의 평가 구간 밖에서 등록 음성을 확보하는 방식이 유리합니다.**', '',
        '이 집계는 음성 청취·모델 추론 없이 공개 원본의 주석으로 계산했습니다. 최종 테스트셋 선정이나 공식 점수가 아닙니다. '
        '원본 음성은 다운로드하지 않았습니다. 등록 후보의 잡음·실제 발성·화자 순도는 청취 검증 전입니다.', '',
        '## 확보와 분모', '',
        '| 항목 | NOTSOFAR | CHiME-6 |', '| --- | ---: | ---: |',
        f"| 중복 제거 원본 회의/세션 | {n['unique_meetings']:,} | {c['unique_meetings']:,} |",
        f"| 고유 화자 ID | {n['unique_speakers']:,} | {c['unique_speakers']:,} |",
        f"| 원본 주석 발화 | {n['native_utterances']:,} | {c['native_utterances']:,} |",
        f"| 회의 길이 합계(시간) | {n['meeting_duration_hours']:.2f} | {c['meeting_duration_hours']:.2f} 이상 |",
        f"| 화자 중복으로 연결된 회의 그룹 | {n['speaker_connected_meeting_groups']} | {c['speaker_connected_meeting_groups']} |",
        '', 'NOTSOFAR 길이는 회의 메타데이터입니다. CHiME-6 길이는 마지막 주석 끝 시각의 합으로, 실제 WAV 길이나 말소리 시간은 아닙니다. '
        '회의 수를 통계적으로 독립인 표본 수라고 해석하지 않습니다. 화자 ID의 실제 동일인 여부를 새로 청취 검증한 것도 아닙니다.', '',
        f"현재 NOTSOFAR 주석에서 확인한 화자 수는 3–8명입니다. 4명인 회의만 고르면 "
        f"{n['speaker_count_strata']['4']['meetings']}개 회의, 단어 시각 기준 Hard 후보 "
        f"{n['speaker_count_strata']['4']['word_timed_hard_candidates']:,}개입니다. "
        '일반 소개의 4–8명·35명·315개와 실제 현재 배포의 집계가 다르므로, 이 보고서는 다운로드한 버전의 값을 사용합니다.', '',
        '## 원래 분할의 중복', '', '| 자료 | 원본 분할 | 회의 | 고유 화자 |', '| --- | --- | ---: | ---: |',
    ]
    for name, dataset in [('NOTSOFAR', n), ('CHiME-6', c)]:
        for split, counts in dataset['split_counts'].items():
            lines.append(f"| {name} | {split} | {counts['meetings']} | {counts['speakers']} |")
    lines += ['',
        'NOTSOFAR train/dev1은 화자 10명이 겹칩니다. 합치면 108개 회의·14명이고, eval 129개 회의·12명과는 화자 ID가 겹치지 않습니다. '
        '전체 연결 그룹은 108개와 129개입니다. 따라서 회의를 무작위로 나누면 화자 중복이 생길 수 있습니다.', '',
        'CHiME-6는 원본 train/dev/eval 사이의 화자 ID 중복이 없습니다. 다만 전체 20개 세션은 화자 기준으로 '
        '2세션짜리 8그룹과 1세션짜리 4그룹으로 연결됩니다. 같은 그룹은 한 평가 분할에 둬야 합니다.', '',
        '## Hard 후보: 같은 이름으로 합산하지 않는 두 집계', '',
        '| 유형 | NOTSOFAR: 단어 시각 기준 후보 | CHiME-6: 발화 구간 기준 임시값 |', '| --- | ---: | ---: |',
    ]
    names = {'overlap_light': '겹침 5% 초과–30% 이하', 'overlap_heavy': '겹침 30% 초과',
             'short_clean': '짧은 발화·겹침 5% 이하', 'short_overlap': '짧은 발화·겹침 5% 초과'}
    for group in TIERS:
        lines.append(f"| {names[group]} | {n['word_timed_native_candidates'].get(group, 0):,} | {c['segment_overlap_proxy'].get(group, 0):,} |")
    lines += [
        f"| 합계 | **{n['word_timed_native_candidates']['hard_all']:,}** | **{c['segment_overlap_proxy']['hard_all']:,} (동일 정의 아님)** |", '',
        '길이·겹침 경계는 기존 `hard_tiers.py`를 재사용했습니다. 다른 화자의 여러 구간은 시간의 합집합으로 계산해 겹친 시간을 중복 가산하지 않습니다. '
        '길이가 0인 정렬 단어는 기존 시간 합집합 정의와 같이 겹침 시간에 0으로 기여합니다.', '',
        f"NOTSOFAR는 자체 단어 시각이 없거나 주변 다른 화자의 시각이 불충분한 {n['word_timed_native_candidates'].get('unresolved_word_timing', 0):,}개를 "
        '미해결로 분리했습니다. 비어 있거나 UNKNOWN/ISSUE/BA가 표시된 전사도 후보에서 제외했습니다. '
        'CHiME-6에는 이번 전사 배포본 기준 단어 시각이 없어 공식 정의의 Hard 수를 계산할 수 없습니다. 임시값은 전사 발화의 전체 시작–끝 구간을 사용한 값입니다.', '',
        '두 자료 모두 원본의 문장/턴 분절을 사용했습니다. AMI 대화행동 발화와 단위가 같지 않으므로 위 수치로 기존 AMI 점수의 분모를 늘리거나 비교하지 않습니다. '
        '새 공식 평가 전 공통 발화 규약과 시각 검수가 필요합니다.', '',
        '## 등록 음성 후보', '',
        '조건: 3초 × 2개, 서로 다른 원본 발화, 서로 겹치지 않음, 발화 양 끝 0.1초 제외, '
        '다른 사람의 전사 발화 구간과 겹치지 않음. 무음·잡음 유무까지 판정한 조건은 아닙니다.', '',
        '| 항목 | NOTSOFAR | CHiME-6 |', '| --- | ---: | ---: |',
        f"| 등록 후보가 있는 원본 발화 수 | {n['reference_candidate_native_utterances']:,} | {c['reference_candidate_native_utterances']:,} |",
        f"| 같은 회의에서 2개 확보 가능한 화자–회의 조합 | {n['pairs_with_two_reference_candidates']:,} / {n['speaker_meeting_pairs']:,} | {c['pairs_with_two_reference_candidates']:,} / {c['speaker_meeting_pairs']:,} |",
        f"| 모든 화자의 후보 2개가 있는 회의 | {n['meetings_with_all_speaker_reference_pairs']} / {n['unique_meetings']} | {c['meetings_with_all_speaker_reference_pairs']} / {c['unique_meetings']} |", '',
        '화자–회의 조합은 동일 인물이 여러 회의에서 반복될 수 있으므로 고유 화자 수가 아닙니다. '
        '아래 구간 검사는 전체 입력 구간 밖에서 각 화자의 등록 후보 2개가 가능한지 확인합니다.', '',
        '| 입력 구간 길이 | NOTSOFAR 개별 가능 구간 / 2인 이상 구간 | CHiME-6 개별 가능 구간 / 2인 이상 구간 |',
        '| --- | ---: | ---: |',
    ]
    for length in ('60', '180', '300'):
        nw, cw = n['window_feasibility'][length], c['window_feasibility'][length]
        lines.append(f"| {int(length)//60}분 | {nw.get('individually_feasible_windows', 0):,} / {nw.get('grid_windows_with_2plus_speakers', 0):,} | "
                     f"{cw.get('individually_feasible_windows', 0):,} / {cw.get('grid_windows_with_2plus_speakers', 0):,} |")
    plan = n['reserved_enrollment_meeting_scenario']
    lines += ['',
        '구간은 각 회의 0초부터 길이별로 겹치지 않게 나눈 탐색 격자입니다. 서로 다른 길이의 결과를 더하면 안 됩니다. '
        '각 구간에 필요한 등록 발화가 다른 후보 구간 안에 있을 수 있으므로, 개별 가능 구간을 모두 동시에 평가에 쓸 수 있다는 뜻도 아닙니다.', '',
        '### NOTSOFAR의 다른 회의를 등록 전용으로 쓰는 대안', '',
        f"화자를 덮는 회의를 탐욕적으로 선택하면 **{plan['reserved_meetings']}개 회의를 등록 전용으로 남기고 "
        f"{plan['retained_meetings']}개 회의·{plan['retained_unique_speakers']}명을 평가 후보로 유지**할 수 있습니다. "
        f"남는 원본 발화 중 단어 시각 기준 Hard 후보는 {plan['retained_word_timed_hard_candidates']:,}개입니다.", '',
        '등록 원천 회의 전체를 채점 대상에서 제외하므로 이 대안은 등록과 평가의 동시 분리도 가능합니다. '
        '원본 eval 그룹에서는 등록 3개/평가 후보 126개, train+dev1 그룹에서는 등록 4개/평가 후보 104개가 되는 제안입니다. '
        '최종 회의 선정이 아니며 구체적인 회의 ID는 로컬 비공개 제안 파일에만 있습니다.', '',
        'CHiME-6에서 회의 전체를 등록용으로 비우면 12개를 남겨야 하므로 비효율적입니다. '
        '긴 동일 세션의 평가 구간 밖에서 확보하는 방식이 더 유리합니다.', '',
        '## 다음 음성 확보의 크기', '',
    ]
    inventory = n['published_audio_inventory_not_downloaded']
    size = sum(item['channel_total_download_bytes'] for item in inventory.values())
    available = sum(item['meetings_with_channel'] for item in inventory.values())
    lines += [
        f"NOTSOFAR 파일 목록에서 공통 원거리 채널 `mc_plaza_0/ch0.wav`가 {available}개 회의 모두에 있습니다. "
        f"이 채널만 전부 받으면 약 {size/1e9:.2f}GB입니다. 파일 목록의 크기를 합산한 값이며 음성 헤더·청취는 아직 확인하지 않았습니다. "
        '전체 기기·합성 학습 자료를 받을 필요는 없습니다.', '',
        '우선 소수 회의를 변환·청취 검증용으로 확보해 등록 후보의 실제 발성·잡음·다른 화자 혼입과 겹침 시각을 검수합니다. '
        '이 검증으로 반복 튜닝한 회의는 최종 평가에서 제외합니다. CHiME-6는 단어 정렬 주석 확보 또는 별도 정렬·검수가 선행돼야 합니다.', '',
        '## 재현과 저장', '',
        f"NOTSOFAR HF revision: `{result['notsofar_revision']}`. "
        '선택한 세 배포본의 주석 711개와 데이터 라이선스 1개, CHiME-6 전사 압축과 라이선스 2개, 총 714개 입력의 SHA256을 검사했습니다.', '',
        '```powershell',
        'python speaker_project/fetch_candidate_metadata.py --notsofar-revision '+result['notsofar_revision'],
        'python speaker_project/audit_candidate_metadata.py',
        'python -m unittest discover -s speaker_project -p test_candidate_metadata_audit.py -v',
        '```', '',
        '원본·회의별 집계·연결 그룹·등록 전용 회의 제안은 git-ignored `.scratch/dataset_audit_20261106/`에 보관합니다. '
        '`summary.json`은 전체 집계이고 `*.private.json` / `meeting_audit.private.csv`는 운영자 확인용 상세 목록입니다. '
        '등록·평가 음성, 최종 구간 목록, 정답을 페이지에 추가하지 않았습니다.', '',
        '두 자료 모두 원본과 정답이 공개된 코퍼스입니다. 평가 구간 목록을 운영자만 보관해도 원본 자체가 비공개이거나 '
        '기존 모델의 학습에 노출되지 않았다고 주장할 수 없습니다.', '',
        '자료 출처: [NOTSOFAR](https://github.com/microsoft/NOTSOFAR1-Challenge), '
        '[NOTSOFAR 데이터](https://huggingface.co/datasets/microsoft/NOTSOFAR), '
        '[CHiME-6](https://openslr.org/150/).', '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=Path('.scratch/dataset_audit_20261106/sources'))
    parser.add_argument('--output', type=Path, default=Path('.scratch/dataset_audit_20261106/analysis'))
    args = parser.parse_args()
    manifest = json.loads((args.sources/'source_manifest.json').read_text(encoding='utf-8'))
    if len(manifest['sources']) != 2:
        raise ValueError('Finish metadata download before audit')
    # A completed source receipt is required; verify raw inputs before counting.
    verified = 0
    for source in manifest['sources']:
        for entry in source['files']:
            data = (args.sources/entry['path']).read_bytes()
            if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('Source receipt mismatch: '+entry['path'])
            verified += 1
    result = {'audit_version': VERSION, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'notsofar_revision': next(s['revision'] for s in manifest['sources'] if s['dataset'] == 'microsoft/NOTSOFAR'),
              'verified_source_files': verified, 'source_manifest': str(args.sources/'source_manifest.json'),
              'source_manifest_sha256': hashlib.sha256((args.sources/'source_manifest.json').read_bytes()).hexdigest(),
              'scope': 'full_source_annotations_not_final_selected_test',
              'reference_policy': {'seconds': 3, 'references_per_speaker': 2, 'edge_margin_seconds': .1,
                                   'different_native_utterances': True, 'audio_verified': False},
              'window_policy': 'nonoverlapping grids per duration; refs outside each window; different windows may need incompatible refs',
              'datasets': {}}
    args.output.mkdir(parents=True, exist_ok=True)
    private_rows = []
    for name, meetings in [('notsofar', load_notsofar(args.sources)), ('chime6', load_chime(args.sources))]:
        audits = [audit_meeting(meeting) for meeting in meetings]
        summary = summarize(meetings, audits)
        if name == 'notsofar':
            summary['published_audio_inventory_not_downloaded'] = audio_index_inventory(args.sources)
        summary['speaker_count_strata'] = {}
        for count in sorted({a['speaker_count'] for a in audits}):
            selected = [a for a in audits if a['speaker_count'] == count]
            summary['speaker_count_strata'][str(count)] = {
                'meetings': len(selected),
                'word_timed_hard_candidates': sum(a['word_timed_native_candidates']['hard_all'] for a in selected),
                'segment_overlap_proxy_hard_candidates': sum(a['segment_overlap_proxy']['hard_all'] for a in selected),
            }
        plan, private_plan = reserved_meeting_plan(meetings, audits)
        summary['reserved_enrollment_meeting_scenario'] = plan
        write_json(args.output/f'{name}_enrollment_reserve_proposal.private.json', private_plan)
        summary['subsets'] = {}
        for split in sorted({s for m in meetings for s in m.splits}):
            selected = [(m, a) for m, a in zip(meetings, audits) if split in m.splits]
            summary['subsets'][split] = summarize([m for m, _ in selected], [a for _, a in selected])
        result['datasets'][name] = summary
        write_json(args.output/f'{name}_meeting_audits.private.json', audits)
        groups = [{'group': i, 'meetings': [m.meeting_id for m in group],
                   'speakers': sorted({s for m in group for s in set(m.attendees) | {u.speaker for u in m.utterances}})}
                  for i, group in enumerate(connected_components(meetings), 1)]
        write_json(args.output/f'{name}_connected_groups.private.json', groups)
        for a in audits:
            private_rows.append({'dataset': name, 'meeting_id': a['meeting_id'],
                                 'splits': '+'.join(a['splits']), 'speakers': a['speaker_count'],
                                 'native_utterances': a['native_utterances'],
                                 'word_timed_hard_candidates': a['word_timed_native_candidates'].get('hard_all', 0),
                                 'segment_proxy_hard_candidates': a['segment_overlap_proxy'].get('hard_all', 0),
                                 'reference_pairs_available': a['pairs_with_two_reference_candidates']})
    write_json(args.output/'summary.json', result)
    (args.output/'REPORT.md').write_text(render_report(result), encoding='utf-8')
    with (args.output/'meeting_audit.private.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(private_rows[0]))
        writer.writeheader()
        writer.writerows(private_rows)
    print(json.dumps(result['datasets'], ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
