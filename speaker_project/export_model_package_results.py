"""Collect a complete isolated run into the existing JSON scoring interface."""
import argparse
from pathlib import Path
from model_package_protocol import load,digest,sha,validate_job_result
from notsofar_submission_protocol import write_submission


def export_run(run,context_path,output):
    run=Path(run);plan=load(run/'plan.json');completion=load(run/'completion.json');context=load(context_path)
    if not completion['complete'] or completion['committed_jobs']!=len(plan['jobs']):raise ValueError('Partial runs are not rankable')
    contract=context['contract']
    if plan['inputs_sha256']!=contract['input_sha256']:raise ValueError('Evaluation input version differs')
    # Index bytes may use platform line endings; bind to the context asset too.
    if plan['conditions_sha256']!=context['assets']['condition_index']['sha256']:raise ValueError('Condition version differs')
    records={}
    for i,j in enumerate(plan['jobs']):
        c=load(run/'committed'/f'{i:04d}.json')
        if c['plan_sha256']!=digest(plan) or c['request_sha256']!=j['request_sha256'] or digest(c['result'])!=c['result_sha256']:raise ValueError('Commit changed')
        receipt=run/c['sandbox_receipt']
        if not receipt.resolve().is_relative_to(run.resolve()) or sha(receipt)!=c['sandbox_receipt_sha256'] or load(receipt)['status']!='success':raise ValueError('Execution receipt changed')
        condition,cid=j['key'].split('__',1)
        if (condition,cid) in records:raise ValueError('Duplicate committed job')
        records[(condition,cid)]=c['result']
    m=plan['package_manifest']
    result=write_submission(output,contract,m['system_id'],m['title'],records)
    return {'jobs':len(records),'target_predictions':result['target_predictions'],'official':False,'package_sha256':plan['package_zip_sha256']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('run','context','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();print(export_run(a.run,a.context,a.output))


if __name__=='__main__':main()
