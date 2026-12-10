"""Experimental full-reference CTC alignment with a bounded Qwen end prior.

Frozen before inference; no reference, original annotations or scorer edits.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from chime_ctc_pilot import normalize_reference
from chime_soft_end_alignment import VERSION, align_with_end_prior
from compare_chime_official_alignment import read_wav

ROOT = Path('.scratch/chime6_soft_end_20261110')
QWEN = Path('.scratch/chime6_second_aligner_20261110/results_fp32_source')
SYNC = Path('.scratch/chime6_sync_20261110')
PILOT = Path('.scratch/chime6_alignment_20261109')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1048576): digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def last_word_unrepaired(alignment):
    words = alignment.get('words', [])
    if not words or not words[-1]['valid_interval']: return False
    raw = alignment['raw_timestamp_seconds'][-2:]
    decoded = alignment['decoded_relative_items'][-1]
    return all(abs(a-b) < 1e-6 for a, b in zip(raw, [decoded['start_time'], decoded['end_time']]))


def boundary_difference(left, right):
    if [w['word'] for w in left] != [w['word'] for w in right]:
        raise ValueError('Reference word sequence changed')
    return [max(abs(a[k]-b[k]) for k in ('start', 'end')) for a, b in zip(left, right)]


def main():
    import onnxruntime as ort
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = [SYNC/'comparison/alignments.private.json', QWEN/'dev_alignments.private.json',
               QWEN/'review_alignments.private.json', QWEN/'terminal_candidates.private.json',
               PILOT/'pilot/alignment_proposals.private.json',
               PILOT/'word_boundary_sample_20261110_v2/active_review.private.json',
               PILOT/'word_boundary_sample_20261110_v2/manifest.private.json']
    baseline, qdev, qreview, candidates, original, reviewed, selection = map(read, sources)
    selected = [x for x in candidates if not any(x['native_repair_changed_last_word'])]
    dev_index = {r['case_id']: r for r in baseline}
    q_index = {r['case_id']: r for r in qdev}
    review_index = {r['case_id']: r for r in reviewed['rows']}
    original_index = {r['case_id']: r for r in original['rows']}
    helper = PILOT/'sources/alignment_helper'
    receipts = read(PILOT/'sources/pilot_source_manifest.json')
    for entry in receipts['files']:
        relative = entry['path'].replace('\\', '/')
        if relative.startswith('alignment_helper/') and sha(PILOT/'sources'/relative) != entry['sha256']:
            raise ValueError('Pinned CTC artifact changed')
    manifest = read(SYNC/'official_audio_manifest.private.json')
    near_receipt = next(f for f in manifest['files'] if f['role'] == 'close_talk')
    far_receipt = next(f for f in manifest['files'] if f['role'] == 'far_field' and f['session'] == near_receipt['session'])
    for receipt in (near_receipt, far_receipt):
        if sha(Path(receipt['path'])) != receipt['excerpt_sha256']: raise ValueError('Official audio changed')
    near, far = read_wav(near_receipt['path']), read_wav(far_receipt['path'])
    signals = {'far_array': far[:, 0], 'near_left': near[:, 0], 'near_right': near[:, 1]}
    jobs = []
    for candidate in selected:
        case = dev_index[candidate['case_id']]
        alignments = [q_index[case['case_id']]['channels'][name] for name in ('near_left', 'near_right')]
        if not all(last_word_unrepaired(a) for a in alignments): raise ValueError('Invalid consensus anchor')
        anchors = [a['words'][-1]['end'] for a in alignments]
        if max(anchors)-min(anchors) > .100001: raise ValueError('No two-channel end agreement')
        for channel, signal in signals.items():
            jobs.append((case, channel, signal, anchors, case['channels'][channel]['words'], 'dev_consensus'))
    review_signal_path = PILOT/'sources/audio/mirror_row0_first300s.wav'
    review_signal = read_wav(review_signal_path)[:, 0]
    skipped_review = []
    for item in qreview:
        case = review_index[item['case_id']]
        if case['status'] != 'reviewed_draft' or not last_word_unrepaired(item['alignment']):
            skipped_review.append({'case_id': case['case_id'], 'reason': 'unjudgeable_or_invalid_or_repaired_last_word'})
            continue
        anchor = item['alignment']['words'][-1]['end']
        jobs.append((case, 'far_array', review_signal, [anchor], original_index[case['case_id']]['words'], 'review_single_channel_exploratory'))
    plan = {'version': VERSION, 'inputs': {str(p): sha(p) for p in sources},
            'audio': {near_receipt['path']: sha(Path(near_receipt['path'])),
                      far_receipt['path']: sha(Path(far_receipt['path'])), str(review_signal_path): sha(review_signal_path)},
            'primary_cap_nats': 4, 'caps_nats': [0, 2, 4], 'prior_margin_seconds': .08,
            'prior_scale_seconds': .16, 'prior_slope_nats': 2,
            'selection': 'Previously flagged 8 candidates, excluding either near-channel native last-word repair; no new outcome selection',
            'dev_cases': [x['case_id'] for x in selected],
            'excluded_dev_candidates': [x['case_id'] for x in candidates if x not in selected],
            'jobs': [{'case_id': c['case_id'], 'channel': n, 'anchor_ends': a, 'cohort': cohort} for c, n, _, a, _, cohort in jobs],
            'skipped_review': skipped_review,
            'fixed_reference': True, 'context_seconds': .3, 'official_scores_modified': False,
            'gold': False, 'user_review_complete': True,
            'interpretation': 'Selection favors known disagreement. Same-model channel agreement is not gold. Near anchors on far audio are annotation diagnostics only.'}
    plan_path = ROOT/'comparison_plan.private.json'
    if plan_path.exists() and read(plan_path) != plan: raise ValueError('Existing frozen plan differs')
    save(plan_path, plan)
    options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(helper/'onnx/model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    vocab = read(helper/'vocab.json')
    results = []
    for case, channel, signal, anchors, old, cohort in jobs:
        first = max(0, round((case['native_start']-.3)*16000))
        last = min(len(signal), round((case['native_end']+.3)*16000))
        clip = signal[first:last]
        clip = ((clip-clip.mean())/np.sqrt(clip.var()+1e-7)).reshape(1, -1).astype(np.float32)
        logits = session.run(None, {'input_values': clip})[0][0]
        words, _ = normalize_reference(case['reference'])
        variants = {}
        for cap in plan['caps_nats']:
            aligned = align_with_end_prior(logits, words, vocab, first/16000, last/16000, anchors, cap)
            if max(boundary_difference(aligned['baseline_words'], old), default=0) > 1e-6:
                raise ValueError('Rerun baseline differs from frozen original')
            differences = boundary_difference(aligned['words'], old)
            aligned['moved_word_indices'] = [i for i, diff in enumerate(differences) if diff > 1e-6]
            aligned['moved_prefix_before_last_two'] = [i for i in aligned['moved_word_indices'] if i < len(words)-2]
            if cohort.startswith('review'):
                aligned['provisional_reference_max_boundary_differences'] = boundary_difference(aligned['words'], case['words'])
                aligned['actually_edited_word_indices'] = [i for i, d in enumerate(boundary_difference(old, case['words'])) if d > .001]
            aligned.pop('baseline_words')
            variants[str(cap)] = aligned
        fa_end = case.get('channels', {}).get(channel, {}).get('related_falign_end')
        results.append({'case_id': case['case_id'], 'cohort': cohort, 'channel': channel,
                        'reference': case['reference'], 'native_start': case['native_start'], 'native_end': case['native_end'],
                        'anchor_ends': anchors, 'related_falign_end_proxy': fa_end,
                        'input_start': first/16000, 'input_end': last/16000, 'variants': variants})
        save(ROOT/'alignments.private.json', results)
        print(case['case_id'], channel, 'end shift', round(variants['4']['words'][-1]['end']-old[-1]['end'], 4), flush=True)
    save(ROOT/'run_metadata.json', {'version': VERSION, 'runtime': {'onnxruntime': ort.__version__, 'numpy': np.__version__},
                                  'providers': session.get_providers(), 'completed_jobs': len(results), 'all_baselines_reproduced': True})


if __name__ == '__main__': main()
