"""Retain all overlapping speakers and compute provisional Hard sensitivity.

Listening-sample exclusions never delete contextual speech. No draft is gold.
"""
import argparse
from pathlib import Path

import numpy as np

from audit_candidate_metadata import IntervalUnion, load_chime, classify
from chime_ctc_pilot import normalize_reference, word_intervals
from compare_chime_official_alignment import read_wav
from chime_hard_sensitivity import sensitivity_band
from chime_expanded_validation import ROOT, PILOT, inputs
from run_chime_soft_end_comparison import read, save, sha


def context_relevant(target, speaker, start, end):
    return (speaker != target['speaker'] and end+.3 > target['native_start']
            and start-.3 < target['native_end'])


def prepare():
    plan, _ = inputs()
    targets = plan['rows']
    rows, mapping = {}, {}
    for meeting in load_chime(Path('.scratch/dataset_audit_20261106/sources')):
        for target in [r for r in targets if r['session'] == meeting.meeting_id]:
            context = []
            for i, u in enumerate(meeting.utterances):
                # A word proposal may extend into the fixed 0.3s input margin.
                # Include neighboring native utterances rather than hiding that speech.
                if not context_relevant(target, u.speaker, u.start, u.end): continue
                case_id = f'{meeting.meeting_id}-{i:05d}'
                context.append(case_id)
                rows[case_id] = {'case_id': case_id, 'session': meeting.meeting_id, 'speaker': u.speaker,
                    'native_start': u.start, 'native_end': u.end, 'reference': u.text, 'flagged': u.flagged}
            mapping[target['case_id']] = context
    selection = PILOT/'word_boundary_sample_20261110_v2'
    overlay_paths = [selection/'active_review.private.json', selection/'excluded_review.private.json']
    extension = ROOT/'context_audio_extension.json'
    context_plan = {'version': 'expanded-context-union-diagnostic-v3-extended-audio', 'target_plan_sha256': sha(ROOT/'plan.private.json'),
        'rows': list(sorted(rows.values(), key=lambda r: r['case_id'])), 'target_context': mapping,
        'overlay_sha256': {str(p): sha(p) for p in overlay_paths},
        'context_audio_extension_sha256': sha(extension),
        'excluded_samples_are_retained_as_context': True, 'official_hard_count': None}
    path = ROOT/'context_plan_v3.private.json'
    if path.exists() and read(path) != context_plan: raise ValueError('Frozen context differs')
    save(path, context_plan)
    print('Frozen context', len(rows), 'unique utterances; targets', len(targets))


def run():
    import onnxruntime as ort
    _, signals = inputs()
    plan = read(ROOT/'context_plan_v3.private.json')
    if sha(ROOT/'plan.private.json') != plan['target_plan_sha256']: raise ValueError('Target plan changed')
    for path, expected in plan['overlay_sha256'].items():
        if sha(Path(path)) != expected: raise ValueError('User review changed')
    extension_path = ROOT/'context_audio_extension.json'
    if sha(extension_path) != plan['context_audio_extension_sha256']: raise ValueError('Context extension changed')
    extension = read(extension_path)
    if sha(Path(extension['path'])) != extension['excerpt_sha256']: raise ValueError('Extended audio changed')
    signals['S02'] = read_wav(extension['path'])[:, 0]
    overlays = {r['case_id']: r for path in plan['overlay_sha256'] for r in read(Path(path))['rows']}
    target_ctc = {r['case_id']: r for r in read(ROOT/'ctc.private.json')}
    helper = PILOT/'sources/alignment_helper'
    for entry in read(PILOT/'sources/pilot_source_manifest.json')['files']:
        relative = entry['path'].replace('\\', '/')
        if relative.startswith('alignment_helper/') and sha(PILOT/'sources'/relative) != entry['sha256']: raise ValueError('CTC model changed')
    vocab = read(helper/'vocab.json')
    options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(helper/'onnx/model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    results = []
    for row in plan['rows']:
        item = dict(row); item.update(words=[], unresolved=False, accepted_gold=False)
        case_id = row['case_id']
        try:
            if case_id in overlays:
                review = overlays[case_id]
                item.update(words=review['words'], unresolved=review['status'] == 'unjudgeable', source='preserved_user_review')
            elif case_id in target_ctc:
                item.update(words=target_ctc[case_id]['baseline_words'], source='expanded_target_ctc')
            elif row['reference'].strip().lower() in ('[noise]', '[laughs]'):
                item['source'] = 'explicit_nonlexical_annotation'
            else:
                words, _ = normalize_reference(row['reference'])
                if not words or row['flagged']: raise ValueError('Missing or flagged lexical reference')
                signal = signals[row['session']]
                if row['native_end'] > len(signal)/16000: raise ValueError('Full reference outside available audio')
                first = max(0, round((row['native_start']-.3)*16000))
                last = min(len(signal), round((row['native_end']+.3)*16000))
                clip = signal[first:last]
                clip = ((clip-clip.mean())/np.sqrt(clip.var()+1e-7)).reshape(1, -1).astype(np.float32)
                logits = session.run(None, {'input_values': clip})[0][0]
                item.update(words=word_intervals(logits, words, vocab, first/16000, last/16000), source='additional_unverified_ctc')
        except ValueError as exc:
            item.update(unresolved=True, source='unresolved_reference', reason=str(exc))
        results.append(item); save(ROOT/'context_alignments_v3.private.json', results)
        print(case_id, item['source'], flush=True)


def target_sensitivity(target, context, delta):
    start, end = target['native_start'], target['native_end']
    # Words are clipped only by the union query, never altered or counted twice.
    intervals = [(w['start'], w['end']) for r in context for w in r['words']]
    unknown = [(r['native_start'], r['native_end']) for r in context if r['unresolved']]
    fraction = IntervalUnion(intervals).coverage(start, end)/(end-start)
    band = sensitivity_band(start, end, intervals, unknown, delta)
    possible_unknown = IntervalUnion((max(0, a-.3), b+.3) for a, b in unknown)
    low, high = classify(end-start, band['perturbed_overlap_min']), classify(end-start, band['perturbed_overlap_max'])
    return {'draft_overlap_fraction': fraction, 'draft_tier': classify(end-start, fraction), **band,
            'unresolved_context_candidates': len(unknown),
            'unresolved_potential_input_support_fraction': possible_unknown.coverage(start, end)/(end-start),
            'tier_sensitive': low != high,
            'hard_membership_sensitive': (low == 'main_like') != (high == 'main_like')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args(); {'prepare': prepare, 'run': run}[args.stage]()
