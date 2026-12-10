"""Operator-only matched-input ASR comparison; no official cutoff is adopted."""
import argparse
import json
import math
from pathlib import Path
import re

from evaluation_io import read, save, sha
from notsofar_asr_metrics import eligibility, hypothesis_words, word_error_rates
from notsofar_asr_reference import normalizer


def tokens_to_words(timestamps, decoded):
    """Recover whitespace-delimited words from official decoded token chunks.

    Character spans locate constituent tokens; timestamps come only from model
    tokens. Does not use reference words or align the model output to gold.
    """
    text = ''.join(t['token'] for t in timestamps)
    if ' '.join(text.split()) != ' '.join(decoded.split()): raise ValueError('Decoded token stream and transcript differ')
    spans = []; position = 0
    for token in timestamps:
        start, end = float(token['start']), float(token['end'])
        if not math.isfinite(start) or not math.isfinite(end) or end < start: raise ValueError('Invalid native token timing')
        spans.append((position, position+len(token['token']), start, end)); position += len(token['token'])
    result = []
    for word in re.finditer(r'\S+', text):
        members = [(a,b) for left,right,a,b in spans if left < word.end() and right > word.start()]
        result.append({'text': word.group(), 'start': min(a for a,b in members), 'end': max(b for a,b in members), 'speaker': 'ASR_SINGLE_STREAM'})
    return result


def aggregate(rows):
    counts = {k: sum(r[k] for r in rows) for k in ('errors','length','insertions','deletions','substitutions')}
    return {**counts, 'error_rate': counts['errors']/counts['length'] if counts['length'] else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.scratch/notsofar_expanded_20261110'))
    p.add_argument('--moss-run', type=Path)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--output', type=Path, required=True); args=p.parse_args()
    if args.output.exists(): raise FileExistsError('Keep earlier comparisons immutable')
    plan = read(args.run/'plan.json'); completion = read(args.run/'completion.json')
    if not completion['complete'] or completion['completed_jobs'] != len(plan['jobs']): raise ValueError('Incomplete ASR reference')
    if plan['input_sha256'] != sha(args.root/'prepared/public_candidate/inputs.jsonl'): raise ValueError('Reference cohort differs')
    source = args.moss_run if args.moss_run is not None else args.root/'colab_public_gpu_fp16_20261110'
    moss = read(source/'candidate_scores.json')
    if not moss['complete'] or moss['data_sha256'] != plan['input_sha256']: raise ValueError('MOSS comparison cohort incomplete or different')
    reference_path = args.root/'asr_reference.v1.private.json'; reference = read(reference_path)
    if moss['asr_reference_sha256'] != sha(reference_path): raise ValueError('MOSS and reference use different ASR protocol')
    baseline = {r['clip_id']:r['asr']['tcorcwer'] for r in moss['per_job'] if r['condition']=='pad0000ms_fwd'}
    if set(baseline) != {j['clip_id'] for j in plan['jobs']}: raise ValueError('Model cohorts differ')
    norm=normalizer(); per_clip=[]; emissions={}; paths=[args.run/'plan.json',args.run/'completion.json',source/'candidate_scores.json',reference_path,Path(__file__)]
    for job in plan['jobs']:
        cid=job['clip_id']; path=args.run/'jobs'/f'{cid}.json'; raw=read(path); paths.append(path)
        if not raw['complete'] or raw['plan_sha256']!=sha(args.run/'plan.json'): raise ValueError('Mixed ASR reference results')
        if raw['input_wav_sha256']!=job['input_wav_sha256']: raise ValueError('Reference input differs')
        if raw['conversation_offset_seconds']!=job['conversation_offset_seconds']: raise ValueError('Wrong crop offset')
        original=read(source/'jobs/pad0000ms_fwd'/f'{cid}.json')
        if original['conversation_offset_seconds']!=raw['conversation_offset_seconds']: raise ValueError('Model inputs differ')
        # Both runners independently checked this same content-addressed WAV.
        words=tokens_to_words(raw['token_timestamps'][0],raw['text'][0]); info=reference['clips'][cid]
        hyp=hypothesis_words(words,cid,raw['conversation_offset_seconds'],info,norm)
        rates=word_error_rates(info['reference'],hyp,reference['collar_seconds'])['tcorcwer']
        if rates['length']!=baseline[cid]['length']: raise ValueError('Different scored reference words')
        per_clip.append({'clip_id':cid,'moss':baseline[cid],'parakeet':rates,'parakeet_normalized_hypothesis_words':len(hyp)})
        emissions[cid]={'native_word_segments':words,'scored_hypothesis_words':hyp}
    totals={model:aggregate([r[model] for r in per_clip]) for model in ('moss','parakeet')}
    influence={model:{r['clip_id']:aggregate([v[model] for v in per_clip if v['clip_id']!=r['clip_id']]) for r in per_clip}
               for model in totals}
    anchor=totals['moss']['error_rate']
    probes=[('baseline_plus_5_percentage_points',anchor+.05),('baseline_times_1_20',anchor*1.2)]
    scenarios=[{'name':name,'threshold':threshold,'illustrative_tolerance_not_adopted':True,
                'outcomes':{m:eligibility(r['error_rate'],threshold) for m,r in totals.items()}} for name,threshold in probes]
    summary={'version':'notsofar-matched-baseline-asr-comparison-v1','official_score':False,'official_threshold':None,
        'unique_meetings':len(per_clip),'condition':'pad0000ms_fwd','model_totals':totals,'per_clip':per_clip,
        'leave_one_meeting_out':influence,'illustrative_rule_sensitivity':scenarios,
        'unchanged_transcript_hybrids_are_not_new_asr_systems':True,
        'limitations':[f'{len(per_clip)} matched meetings; no cutoff calibration or general model ranking.',
                      'MOSS is integrated multi-speaker output; Parakeet is ASR-only and single stream.',
                      'Different CPU/GPU runtimes; comparison is accuracy only, not speed.',
                      'Parakeet native token times grouped into words; common normalization, mask and 5s collar.'],
        'source_sha256':{str(path):sha(path) for path in paths}}
    args.output.mkdir(parents=True);save(args.output/'summary.json',summary);save(args.output/'emissions.private.json',emissions)
    print(json.dumps(totals,indent=2));print('No official threshold adopted')


if __name__=='__main__':main()
