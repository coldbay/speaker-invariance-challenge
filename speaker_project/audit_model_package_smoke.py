"""Operator-only single-job smoke audit. Never infer invariance from one job."""
import argparse
from pathlib import Path
from model_package_protocol import load,save,sha,digest
from evaluate_notsofar_submission import load_context
from notsofar_submission_protocol import validate_submission
from notsofar_asr_metrics import hypothesis_words,word_error_rates
from notsofar_asr_reference import normalizer


def audit(run,context_path,baseline,output):
    run=Path(run);plan=load(run/'plan.json');completion=load(run/'completion.json')
    if completion['committed_jobs']!=1 or completion['complete']:raise ValueError('Expected a separate one-job smoke run')
    commit=load(run/'committed/0000.json')
    if commit['plan_sha256']!=digest(plan) or commit['result_sha256']!=digest(commit['result']) or commit['request_sha256']!=plan['jobs'][0]['request_sha256']:raise ValueError('Commit changed')
    context,_,reference=load_context(context_path)
    if plan['inputs_sha256']!=context['contract']['input_sha256'] or plan['conditions_sha256']!=context['assets']['condition_index']['sha256']:raise ValueError('Evaluation input version differs')
    baseline=validate_submission(baseline,context['contract'])['records']
    condition,cid=plan['jobs'][0]['key'].split('__',1);row=commit['result'];info=reference['clips'][cid]
    def asr(value):
        hyp=hypothesis_words(value['segments'],cid,value['conversation_offset_seconds'],info,normalizer())
        return word_error_rates(info['reference'],hyp,reference['collar_seconds'])
    receipt=run/commit['sandbox_receipt'];assert sha(receipt)==commit['sandbox_receipt_sha256']
    diagnostics=receipt.parent/'output/diagnostics.json'
    old={p['segment_id']:p['speaker'] for p in baseline[(condition,cid)]['predictions']}
    result={'version':'notsofar-isolated-model-smoke-audit-v1','official':False,'clip_id':cid,'condition':condition,
        'completed_jobs':1,'planned_full_run_jobs':completion['planned_jobs'],'full_run_complete':False,
        'invariance_score':None,'rank':None,'not_mixed_with_colab_fp16_scores':True,
        'package_sha256':plan['package_zip_sha256'],'result_sha256':commit['result_sha256'],'sandbox_receipt':load(receipt),
        'diagnostics':load(diagnostics),'predictions':len(row['predictions']),'asr_segments':len(row['segments']),
        'same_target_predictions_as_colab_fp16':sum(p['speaker']==old[p['segment_id']] for p in row['predictions']),
        'single_job_cpu_asr':asr(row),'single_job_existing_colab_asr':asr(baseline[(condition,cid)]),
        'operator_only_gold_access':True,'participant_gold_access':False,'private_model_inference_performed':False}
    save(output,result);print('Actual isolated MOSS job audited:',len(row['predictions']),'targets,',len(row['segments']),'ASR segments')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('run','context','baseline','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();audit(a.run,a.context,a.baseline,a.output)
