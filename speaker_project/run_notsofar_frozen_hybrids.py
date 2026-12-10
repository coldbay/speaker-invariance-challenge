"""Apply the existing frozen embedding relink/verify methods, without labels.

TAU=0.10 and cluster duration=0.5s come unchanged from the earlier AMI code.
Only target speaker predictions change; MOSS transcript/times remain intact.
"""
import argparse
from pathlib import Path

from evaluation_io import read, read_jsonl, save, sha
from hybrid_verify import TAU, MIN_CLUSTER_SEGMENT, Embedder, clip_context, hybrid_predictions, verify
from make_pilot_condition_inputs import jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.data/'inputs.jsonl')
    if any(r['split'] != 'public_candidate' for r in rows): raise ValueError('Public only in this phase')
    parent_plan = read(args.run/'plan.json')
    if parent_plan['input_sha256'] != sha(args.data/'inputs.jsonl'): raise ValueError('Input version differs')
    old_code = Path(__file__).with_name('hybrid_verify.py')
    source_plan = {'version': 'notsofar-frozen-embedding-methods-v1', 'input_sha256': sha(args.data/'inputs.jsonl'),
        'parent_run_plan_sha256': sha(args.run/'plan.json'), 'tau': TAU, 'minimum_cluster_seconds': MIN_CLUSTER_SEGMENT,
        'existing_method_sha256': sha(old_code), 'wespeaker_manifest_sha256': sha(args.model_dir/'manifest.json'),
        'labels_read': False, 'hyperparameters_tuned_on_notsofar': False, 'transcripts_and_timestamps_modified': False,
        'methods': ['moss_relink', 'moss_relink_verify', 'wespeaker_reference'],
        'wespeaker_condition_policy': 'Original utterance/reference PCM embeddings are reused across conditions by design; not ten independent acoustic inferences'}
    if args.output.exists(): raise FileExistsError('Preserve previous inference; use a new output folder')
    args.output.mkdir(parents=True); save(args.output/'plan.json', source_plan)
    embed = Embedder(args.model_dir, threads=2)
    contexts = {r['clip_id']: clip_context(r, args.data, embed) for r in rows}
    by_id = {r['clip_id']: r for r in rows}
    records = []
    for job in jobs(rows):
        cid, condition = job['clip_id'], job['condition']
        path = args.run/'jobs'/condition/f'{cid}.json'; raw = read(path)
        if raw['plan_sha256'] != source_plan['parent_run_plan_sha256']: raise ValueError('Mixed parent results')
        relinked, corrected, mapping, similarities = hybrid_predictions(raw['segments'], raw['conversation_offset_seconds'],
            by_id[cid]['segments'], contexts[cid], embed)
        reference = verify([dict(p, speaker=None) for p in relinked], contexts[cid])
        records.append({'condition': condition, 'clip_id': cid, 'parent_raw_sha256': sha(path),
            'emission_sha256': __import__('hashlib').sha256(__import__('json').dumps(raw['segments'], sort_keys=True).encode()).hexdigest(),
            'predictions': {'moss_relink': relinked, 'moss_relink_verify': corrected, 'wespeaker_reference': reference},
            'relinked_mapping': mapping, 'cluster_cosines': similarities})
        save(args.output/'predictions.private.json', records)
        print(len(records), '/', len(jobs(rows)), condition, cid, flush=True)
    save(args.output/'completion.json', {'completed_jobs': len(records), 'planned_jobs': len(jobs(rows)), 'complete': len(records) == len(jobs(rows)),
                                       'embedding_cache_entries': len(embed.cache)})


if __name__ == '__main__': main()
