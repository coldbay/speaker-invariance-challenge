"""Connect verified inference results to a strict operator-only evaluation.

Exports the three primary comparisons plus a separate relink ablation. No
models run, no private inference occurs, and no official policy is adopted.
"""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import wave

from evaluation_io import read, read_jsonl, save, sha
from evaluate_submission import CONDITIONS
from notsofar_submission_protocol import digest_json, write_submission
from evaluate_notsofar_submission import CONTEXT_VERSION, evaluate_submission, preview_ranking
from notsofar_asr_reference import SOURCE


def make_context(root, run, output, allowance=None):
    data=root/'prepared/public_candidate';inputs=read_jsonl(data/'inputs.jsonl')
    if any(r['split']!='public_candidate' for r in inputs):raise ValueError('Public candidate preview only')
    if allowance is not None:
        import math
        if not math.isfinite(allowance) or allowance < 0:raise ValueError('Invalid illustrative allowance')
    freeze=read(root/'candidate_freeze.v2.private.json')
    for path,digest in freeze['files'].items():
        if sha(root/path)!=digest:raise ValueError('Frozen candidate changed: '+path)
    baseline=read(run/'candidate_scores.json');plan=read(run/'plan.json');receipt=read(run/'import_receipt.json')
    if not baseline['complete'] or baseline['data_sha256']!=sha(data/'inputs.jsonl'):raise ValueError('Baseline incomplete or different')
    if baseline['run_plan_sha256']!=sha(run/'plan.json') or sha(run/'original_results.zip')!=receipt['archive_sha256']:
        raise ValueError('Baseline lineage differs')
    clips={}
    for row in inputs:
        with wave.open(str(data/row['audio']),'rb') as audio:
            if (audio.getnchannels(),audio.getsampwidth(),audio.getframerate())!=(1,2,16000):raise ValueError('Unexpected PCM')
            seconds=audio.getnframes()/audio.getframerate()
        clips[row['clip_id']]={'speakers':sorted(row['registered_speakers']),
            'target_ids':[p['segment_id'] for p in row['segments']],'seconds':seconds}
    index_path=root/'conditions/public_candidate/condition_inputs.jsonl';variants=read_jsonl(index_path)
    jobs={c:{} for c in CONDITIONS}
    for v in variants:
        cid=v['clip_id'];offset=v['conversation_offset_seconds']
        if v['condition'] not in jobs or cid not in clips or cid in jobs[v['condition']]:raise ValueError('Bad condition index')
        jobs[v['condition']][cid]={'offset':offset,'seconds':offset+clips[cid]['seconds']}
    if any(set(v)!=set(clips) for v in jobs.values()):raise ValueError('Incomplete conditions')
    contract={'input_sha256':sha(data/'inputs.jsonl'),
              'conditions_sha256_lf':hashlib.sha256(index_path.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
              'clips':clips,'jobs':jobs}
    baseline_asr={}
    for condition in CONDITIONS:
        rows=[r['asr']['tcorcwer'] for r in baseline['per_job'] if r['condition']==condition]
        if len(rows)!=len(clips):raise ValueError('Baseline condition incomplete')
        baseline_asr[condition]={k:sum(r[k] for r in rows) for k in ('errors','length')}
    assets={'inputs':data/'inputs.jsonl','labels':data/'labels.jsonl','asr_reference':root/'asr_reference.v1.private.json',
            'condition_index':index_path,'normalizer_receipt':SOURCE/'source_manifest.json',
            'baseline_scores':run/'candidate_scores.json','baseline_plan':run/'plan.json'}
    if baseline['asr_reference_sha256']!=sha(assets['asr_reference']):raise ValueError('ASR reference differs')
    reference=read(assets['asr_reference'])
    if reference['normalizer_receipt_sha256']!=sha(assets['normalizer_receipt']):raise ValueError('Normalizer differs')
    codes=['notsofar_submission_protocol.py','evaluate_notsofar_submission.py','build_notsofar_evaluation_preview.py',
           'evaluation_io.py','evaluate_submission.py','score_predictions.py','hard_tiers.py',
           'notsofar_asr_metrics.py','notsofar_asr_reference.py','paired_asr_guardrail.py']
    context={'version':CONTEXT_VERSION,'official':False,'official_dataset_adopted':False,
             'fixed_challenge_baseline_adopted':False,'asr_policy_adopted':False,'asr_allowance':allowance,
             'meeteval_version':importlib.metadata.version('meeteval'),'contract':contract,'baseline_asr':baseline_asr,
             'assets':{k:{'path':str(p.resolve()),'sha256':sha(p)} for k,p in assets.items()},
             'code_sha256':{str((Path(__file__).parent/name).resolve()):sha(Path(__file__).parent/name) for name in codes}}
    if context['meeteval_version']!='0.4.3':raise ValueError('Need pinned metric version 0.4.3')
    context['evaluation_id']=digest_json(context);save(output,context)
    return context


def export_known_results(root, run, hybrids, contract, output):
    plan=read(run/'plan.json');hplan=read(hybrids/'plan.json');hrows=read(hybrids/'predictions.private.json')
    if hplan['parent_run_plan_sha256']!=sha(run/'plan.json') or hplan['input_sha256']!=contract['input_sha256']:
        raise ValueError('Hybrid parent differs')
    hmap={(r['condition'],r['clip_id']):r for r in hrows}
    if len(hmap)!=len(plan['jobs']):raise ValueError('Hybrid cohort incomplete')
    configurations=[('moss','MOSS 원본','integrated',None),
                    ('proposed','제안 기법: 재연결·검증 보정','integrated','moss_relink_verify'),
                    ('wespeaker_reference','WeSpeaker 참고군','speaker_reference','wespeaker_reference'),
                    ('relink_ablation','단계별 분석: 화자 재연결만','ablation','moss_relink')]
    all_records={system:{} for system,_,_,_ in configurations}
    source_hashes={str(run/'plan.json'):sha(run/'plan.json'),str(hybrids/'plan.json'):sha(hybrids/'plan.json'),
                   str(hybrids/'predictions.private.json'):sha(hybrids/'predictions.private.json')}
    for job in plan['jobs']:
        key=job['condition'],job['clip_id'];path=run/'jobs'/key[0]/f'{key[1]}.json';raw=read(path);h=hmap[key]
        source_hashes[str(path)]=sha(path)
        if h['parent_raw_sha256']!=sha(path) or raw['plan_sha256']!=sha(run/'plan.json'):raise ValueError('Run source changed')
        emitted=hashlib.sha256(__import__('json').dumps(raw['segments'],sort_keys=True).encode()).hexdigest()
        if h['emission_sha256']!=emitted:raise ValueError('Hybrid changed ASR emission')
        for system,title,role,method in configurations:
            predictions=raw['predictions'] if method is None else h['predictions'][method]
            segments=None if role=='speaker_reference' else [{k:s[k] for k in ('start','end','speaker','text')} for s in raw['segments']]
            all_records[system][key]={'clip_id':key[1],'conversation_offset_seconds':raw['conversation_offset_seconds'],
                'predictions':[{k:p[k] for k in ('segment_id','speaker')} for p in predictions],'segments':segments}
    for system,title,role,method in configurations:
        write_submission(output/system,contract,system,title,all_records[system])
    return configurations,source_hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.scratch/notsofar_meetings_v2_20261123'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--asr-allowance',type=float,help='Illustrative draft policy only; default remains unconfigured')
    args=parser.parse_args();root=args.root;run=root/'colab_public_gpu_fp16_20261123';hybrids=root/'frozen_hybrids_colab_20261123'
    if args.output.exists():raise FileExistsError('Use a new evaluation preview folder')
    args.output.mkdir(parents=True);context_path=args.output/'evaluation_context.private.json'
    context=make_context(root,run,context_path,args.asr_allowance)
    configurations,source_hashes=export_known_results(root,run,hybrids,context['contract'],args.output/'normalized_results')
    legacy=read(run/'analysis/summary.json');reports=[]
    legacy_names={'moss':'moss','proposed':'moss_relink_verify','wespeaker_reference':'wespeaker_reference','relink_ablation':'moss_relink'}
    for system,title,role,method in configurations:
        report=evaluate_submission(args.output/'normalized_results'/system,context_path,role)
        if report['attribution']!=legacy['methods'][legacy_names[system]]:raise ValueError('Normalized attribution changed')
        if role!='speaker_reference':
            actual={c:r['tcorcwer'] for c,r in report['asr_per_condition'].items()}
            expected=legacy['asr_from_unchanged_moss_emissions']['tcorcwer']['per_condition']
            if actual!=expected:raise ValueError('Recomputed ASR changed')
        save(args.output/'scores'/f'{system}.json',report);reports.append(report)
        print(system,'Main',report['attribution']['main']['invariant_correct'],'Hard',report['attribution']['hard']['all']['invariant_correct'],report['rank_status'],flush=True)
    def compact(report):
        return {k:report[k] for k in ('system_id','title','operator_role','rank_status','rank')}|{
            'main':report['attribution']['main'],'hard':report['attribution']['hard'],'asr_guardrail':report['asr_guardrail']}
    primary=[compact(r) for r in reports if r['operator_role']!='ablation']
    ablation=[compact(r) for r in reports if r['operator_role']=='ablation']
    save(args.output/'comparison_preview.json',{'version':CONTEXT_VERSION,'evaluation_id':context['evaluation_id'],
        'official':False,'asr_policy_adopted':False,'primary_comparison':primary,'ablation_analysis':ablation,
        'preview_ranking':preview_ranking(reports),'model_code_executed':False,'private_model_inference_performed':False})
    save(args.output/'normalization_lineage.private.json',{'source_sha256':source_hashes,
        'attribution_matches_previous_scores':True,'recomputed_asr_matches_previous_scores':True,
        'primary_comparisons':len(primary),'ablation_comparisons':len(ablation),
        'asr_scores_trusted_from_participant':False,'operator_labels_in_result_payloads':False})
    print('Verified 3 primary comparisons + 1 ablation; official ranking remains disabled.')


if __name__=='__main__':main()
