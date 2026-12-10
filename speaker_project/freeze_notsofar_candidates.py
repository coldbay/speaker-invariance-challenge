"""Content-addressed engineering snapshot; not a blanket gold approval."""
from pathlib import Path

from notsofar_expand import ROOT, get_plan
from run_chime_soft_end_comparison import read, save, sha


def main():
    plan = get_plan()
    decisions = ROOT/'public_listening_review/review_decisions.private.json'
    review = read(decisions)
    if review['sample_review_status'] != 'complete' or len(review['decisions']) != 3: raise ValueError('Listening sample incomplete')
    files = [ROOT/'plan.private.json', ROOT/'audio_manifest.private.json', ROOT/'validation_summary.json', decisions,
             ROOT/'public_listening_review/review.private.json']
    for split in ('public_candidate', 'private_candidate'):
        data = ROOT/'prepared'/split; conditions = ROOT/'conditions'/split
        files += [data/name for name in ('inputs.jsonl', 'labels.jsonl', 'dataset_manifest.json', 'enrollment_manifest.private.json')]
        files += sorted((data/'audio').glob('*.wav')) + sorted((data/'references').glob('*.wav'))
        files += [conditions/'plan.json', conditions/'condition_inputs.jsonl']
    snapshot = {'version': 'notsofar-engineering-candidate-freeze-v1', 'source_revision': plan['revision'],
        'dataset_version': 'notsofar-native-word-union-candidate-v1', 'official_dataset_adopted': False,
        'public_listening_sample': {'reviewed': 3, 'usable': sum(r['audibility_decision'] == 'usable' for r in review['decisions']),
                                    'scope': 'audibility only; no full-word or speaker-gold approval'},
        'whole_dataset_human_verified': False, 'private_model_tuning_allowed': False,
        'files': {str(p.relative_to(ROOT)): sha(p) for p in files}}
    path = ROOT/'candidate_freeze.v1.private.json'
    if path.exists() and read(path) != snapshot: raise ValueError('Frozen candidate changed; use a new version')
    save(path, snapshot)
    print('Candidate snapshot frozen:', len(files), 'files;', sha(path))


if __name__ == '__main__': main()
