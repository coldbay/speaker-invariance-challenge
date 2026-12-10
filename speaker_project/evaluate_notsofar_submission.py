"""Operator result validation, attribution/ASR scoring, and draft rank preview.

Only JSON results are read. This is not a model-package execution service.
Public candidate evaluation only; official adoption remains false.
"""
import argparse
import importlib.metadata
from pathlib import Path

from evaluation_io import read, read_jsonl, save, sha
from evaluate_submission import CONDITIONS, score
from notsofar_submission_protocol import VERSION, digest_json, validate_submission
from notsofar_asr_metrics import hypothesis_words, word_error_rates
from notsofar_asr_reference import normalizer
from paired_asr_guardrail import paired_asr_guardrail

ROLES = ('integrated','speaker_reference','ablation','unreviewed')
CONTEXT_VERSION = 'notsofar-operator-evaluation-preview-v1'


def load_context(path):
    context = read(path)
    if context['version'] != CONTEXT_VERSION or context['official'] is not False: raise ValueError('Draft context required')
    core = {k:v for k,v in context.items() if k != 'evaluation_id'}
    if context['evaluation_id'] != digest_json(core): raise ValueError('Evaluation context changed')
    for asset in context['assets'].values():
        if sha(Path(asset['path'])) != asset['sha256']: raise ValueError('Evaluation asset changed')
    for source,digest in context['code_sha256'].items():
        if sha(Path(source)) != digest: raise ValueError('Scoring source version changed; create a new context')
    if importlib.metadata.version('meeteval') != context['meeteval_version']: raise ValueError('ASR metric runtime differs')
    truth = read_jsonl(Path(context['assets']['labels']['path']))
    if any(r['split'] != 'public_candidate' for r in truth): raise ValueError('Public preview only; private evaluation not enabled')
    if set(context['contract']['clips']) != {r['clip_id'] for r in truth}: raise ValueError('Context cohort differs')
    return context, truth, read(Path(context['assets']['asr_reference']['path']))


def evaluate_submission(folder, context_path, operator_role='unreviewed'):
    if operator_role not in ROLES: raise ValueError('Unknown operator role')
    context, truth, reference = load_context(context_path)
    checked = validate_submission(folder,context['contract']); records = checked['records']
    table = {key:{p['segment_id']:p['speaker'] for p in row['predictions']} for key,row in records.items()}
    attribution = score(table,truth); asr = {}; per_job = []
    if checked['missing_asr_jobs'] == 0:
        norm = normalizer()
        for (condition,cid),row in records.items():
            info = reference['clips'][cid]
            hyp = hypothesis_words(row['segments'],cid,row['conversation_offset_seconds'],info,norm)
            rates = word_error_rates(info['reference'],hyp,reference['collar_seconds'])
            per_job.append({'condition':condition,'clip_id':cid,'asr':rates})
        for condition in CONDITIONS:
            asr[condition] = {}
            for metric in ('tcorcwer','tcpwer'):
                rows = [r['asr'][metric] for r in per_job if r['condition']==condition]
                counts = {k:sum(r[k] for r in rows) for k in ('errors','length','insertions','deletions','substitutions')}
                asr[condition][metric] = {**counts,'error_rate':counts['errors']/counts['length']}
        guard = paired_asr_guardrail({c:v['tcorcwer'] for c,v in asr.items()},
                                    context['baseline_asr'],CONDITIONS,context['asr_allowance'])
    else: guard = {'status':'missing_asr_output','eligible':False}
    if operator_role=='speaker_reference': rank_status='reference_only'
    elif operator_role=='ablation': rank_status='ablation_only'
    elif operator_role=='unreviewed': rank_status='operator_review_pending'
    elif checked['missing_asr_jobs']: rank_status='missing_asr_output'
    elif guard['eligible'] is None: rank_status='asr_policy_pending'
    elif not guard['eligible']: rank_status='asr_above_allowance'
    else: rank_status='draft_eligible'
    return {'version':CONTEXT_VERSION,'official':False,'evaluation_id':context['evaluation_id'],
        'submission_protocol':VERSION,'system_id':checked['manifest']['system_id'],'title':checked['manifest']['title'],
        'operator_role':operator_role,'classification_source':'operator argument, not participant metadata',
        'group':'ablation' if operator_role=='ablation' else 'primary_comparison',
        'format_valid':True,'condition_jobs':len(records),'target_predictions':checked['target_predictions'],
        'missing_asr_jobs':checked['missing_asr_jobs'],'attribution':attribution,'asr_per_condition':asr,
        'asr_per_job':per_job,'asr_guardrail':guard,'rank_status':rank_status,'preview_rank_eligible':rank_status=='draft_eligible',
        'rank':None,'official_dataset_adopted':False,'private_model_inference_performed':False,
        'context_sha256':sha(context_path),'submission_source_files':checked['source_files']}


def preview_ranking(reports):
    if not reports: return []
    if len({r['evaluation_id'] for r in reports}) != 1: raise ValueError('Do not mix evaluation versions or policies')
    if len({r['system_id'] for r in reports}) != len(reports): raise ValueError('Duplicate system in preview')
    eligible = sorted((r for r in reports if r['preview_rank_eligible'] and r['operator_role']=='integrated' and r['rank_status']=='draft_eligible'),
                      key=lambda r:(-r['attribution']['hard']['all']['invariant_correct'],r['system_id']))
    if len({r['attribution']['hard']['all']['utterances'] for r in eligible}) > 1: raise ValueError('Mixed score denominators')
    result=[];previous=None;rank=None
    for position,row in enumerate(eligible,1):
        correct=row['attribution']['hard']['all']['invariant_correct']
        if correct!=previous:rank=position
        previous=correct
        result.append({'system_id':row['system_id'],'rank':rank,'hard_invariant_correct':correct,
                       'hard_utterances':row['attribution']['hard']['all']['utterances'],'official':False})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',type=Path,required=True)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--operator-role',choices=ROLES,default='unreviewed');args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve earlier scores')
    result=evaluate_submission(args.submission,args.context,args.operator_role);save(args.output,result)
    print(result['system_id'],result['rank_status'],'Hard',result['attribution']['hard']['all']['invariant_correct'])


if __name__=='__main__':main()
