"""Public-only ASR and speaker reference scores on the expanded cohort."""
import argparse
from collections import Counter
from pathlib import Path

from compare_parakeet_asr import aggregate, tokens_to_words
from evaluation_io import read, read_jsonl, save, sha
from hard_tiers import tier
from notsofar_asr_metrics import hypothesis_words, word_error_rates
from notsofar_asr_reference import normalizer


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root;data=root/'prepared/public_candidate'
    labels=read_jsonl(data/'labels.jsonl')
    if any(r['split']!='public_candidate' for r in labels):raise ValueError('Never score private data in this phase')
    wroot=root/'public_wespeaker_run';wplan=read(wroot/'run_manifest.json')
    proot=root/'public_parakeet_cpu_reference_run';pplan=read(proot/'plan.json');completion=read(proot/'completion.json')
    for plan in (wplan,pplan):
        if plan.get('inputs_sha256',plan.get('input_sha256'))!=sha(data/'inputs.jsonl'):raise ValueError('Input version differs')
    if not completion['complete'] or completion['completed_jobs']!=len(labels):raise ValueError('ASR incomplete')
    wpreds={r['clip_id']:{p['segment_id']:p['speaker'] for p in r['predictions']} for r in read_jsonl(wroot/'predictions.jsonl')}
    scores=Counter();refpath=root/'asr_reference.v1.private.json';reference=read(refpath);norm=normalizer();asr=[];empty=Counter()
    paths=[data/'inputs.jsonl',data/'labels.jsonl',wroot/'run_manifest.json',wroot/'predictions.jsonl',proot/'plan.json',refpath,Path(__file__),Path('speaker_project/compare_parakeet_asr.py')]
    for row in labels:
        cid=row['clip_id']
        for u in row['utterances']:
            group='main' if u['score_eligible'] else tier(u)
            if not norm(u['text']): empty[group]+=1
            scores[group+'_total']+=1;scores[group+'_correct']+=wpreds[cid].get(u['segment_id'])==u['speaker']
            if group!='main':scores['hard_total']+=1;scores['hard_correct']+=wpreds[cid].get(u['segment_id'])==u['speaker']
        path=proot/'jobs'/f'{cid}.json';raw=read(path);paths.append(path)
        if raw['plan_sha256']!=sha(proot/'plan.json') or not raw['complete']:raise ValueError('Mixed ASR run')
        job=next(j for j in pplan['jobs'] if j['clip_id']==cid)
        if raw['input_wav_sha256']!=job['input_wav_sha256']:raise ValueError('ASR source input differs')
        words=tokens_to_words(raw['token_timestamps'][0],raw['text'][0]);info=reference['clips'][cid]
        hyp=hypothesis_words(words,cid,raw['conversation_offset_seconds'],info,norm)
        asr.append({'clip_id':cid,**word_error_rates(info['reference'],hyp,reference['collar_seconds'])['tcorcwer']})
    result={'version':'notsofar-expanded-public-reference-scores-v1','official_score':False,'invariance_measured':False,
        'public_meetings':len(labels),'wespeaker_single_input':dict(scores),'parakeet_tcorcwer':aggregate(asr),'parakeet_per_clip':asr,
        'matched_expanded_moss_result_available':False,'asr_threshold':None,'private_model_inference_performed':False,
        'targets_empty_under_asr_normalization':dict(empty),
        'source_sha256':{str(p):sha(p) for p in paths}}
    output=root/'public_reference_scores.json'
    if output.exists():raise FileExistsError('Preserve previous scores')
    save(output,result)
    print(__import__('json').dumps({k:v for k,v in result.items() if k not in ('source_sha256','parakeet_per_clip')},indent=2))


if __name__=='__main__':main()
