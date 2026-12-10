"""Strict, JSON-only result contract for an operator evaluation preview.

This module never executes submitted code. Operator roles and ASR policy are
not participant-controlled metadata. Existing legacy scorers are unchanged.
"""
import hashlib
import json
import math
from pathlib import Path
import re

from evaluation_io import save, sha
from evaluate_submission import CONDITIONS

VERSION = 'notsofar-prefix-result-submission-v1'
MAX_FILE_BYTES = 16*1024*1024
MAX_SEGMENTS_PER_CLIP = 10000
MAX_ANONYMOUS_SPEAKERS = 32


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError('Duplicate JSON key: '+key)
        result[key] = value
    return result


def parse_json(text):
    def invalid(value): raise ValueError('Non-finite JSON value: '+value)
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=invalid)


def read_bounded(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('Not a regular bounded result file: '+path.name)
    return path.read_text(encoding='utf-8-sig')


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def validate_submission(folder, contract):
    """Require every clip/target exactly once; explicit null counts as wrong."""
    folder = Path(folder)
    expected_names = {'submission.json'} | {c+'.jsonl' for c in CONDITIONS}
    if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != expected_names:
        raise ValueError('Need manifest and exactly ten condition JSONL files')
    manifest = parse_json(read_bounded(folder/'submission.json'))
    if not isinstance(manifest,dict) or set(manifest) != {'protocol','system_id','title','input_sha256','conditions_sha256_lf','files'}:
        raise ValueError('Unexpected submission metadata; operator classification is external')
    if manifest['protocol'] != VERSION: raise ValueError('Submission protocol differs')
    if not isinstance(manifest['system_id'],str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',manifest['system_id']):
        raise ValueError('Invalid system ID')
    if not isinstance(manifest['title'],str) or not 1 <= len(manifest['title']) <= 160:
        raise ValueError('Invalid title')
    for key in ('input_sha256','conditions_sha256_lf'):
        if manifest[key] != contract[key]: raise ValueError('Submission input/condition version differs: '+key)
    if not isinstance(manifest['files'],dict) or set(manifest['files']) != expected_names-{'submission.json'}:
        raise ValueError('Manifest file list differs')
    clips = contract['clips']; records = {}; prediction_count = 0; missing_asr = 0
    for condition in CONDITIONS:
        path = folder/(condition+'.jsonl'); text = read_bounded(path)
        if sha(path) != manifest['files'][path.name]: raise ValueError('Result file hash differs: '+path.name)
        rows = [parse_json(line) for line in text.splitlines() if line.strip()]
        seen = set()
        if len(rows) != len(clips): raise ValueError('Missing or extra clip records')
        for row in rows:
            if not isinstance(row,dict) or set(row) != {'clip_id','predictions','segments','conversation_offset_seconds'}:
                raise ValueError('Unexpected result record fields')
            cid = row['clip_id']
            if not isinstance(cid,str) or cid not in clips or cid in seen: raise ValueError('Unknown or duplicate clip ID')
            seen.add(cid); clip = clips[cid]; variant = contract['jobs'][condition][cid]
            offset = row['conversation_offset_seconds']
            if type(offset) not in (float,int) or not math.isfinite(offset) or abs(offset-variant['offset']) > 1e-7:
                raise ValueError('Wrong conversation time offset')
            predictions = row['predictions']
            if not isinstance(predictions,list) or len(predictions) != len(clip['target_ids']):
                raise ValueError('Every target requires an explicit prediction or null')
            targets = set()
            for prediction in predictions:
                if not isinstance(prediction,dict) or set(prediction) != {'segment_id','speaker'}:
                    raise ValueError('Unexpected prediction fields')
                sid, speaker = prediction['segment_id'], prediction['speaker']
                if not isinstance(sid,str) or sid not in clip['target_ids'] or sid in targets:
                    raise ValueError('Unknown or duplicate target ID')
                if speaker is not None and (not isinstance(speaker,str) or speaker not in clip['speakers']):
                    raise ValueError('Unknown registered speaker ID')
                targets.add(sid); prediction_count += 1
            segments = row['segments']
            if segments is None: missing_asr += 1
            else:
                if not isinstance(segments,list) or len(segments) > MAX_SEGMENTS_PER_CLIP: raise ValueError('Invalid segment list')
                anonymous = set()
                for segment in segments:
                    if not isinstance(segment,dict) or set(segment) != {'start','end','speaker','text'}:
                        raise ValueError('Unexpected ASR segment fields')
                    left, right = segment['start'], segment['end']
                    if any(type(v) not in (float,int) or not math.isfinite(v) for v in (left,right)):
                        raise ValueError('Non-finite or invalid segment timestamp')
                    if not 0 <= left < right <= variant['seconds']+1e-7: raise ValueError('ASR timestamp outside input audio')
                    if not isinstance(segment['speaker'],str) or not 1 <= len(segment['speaker']) <= 128:
                        raise ValueError('Invalid anonymous speaker ID')
                    if not isinstance(segment['text'],str) or len(segment['text']) > 100000:
                        raise ValueError('Invalid emitted transcript')
                    anonymous.add(segment['speaker'])
                if len(anonymous) > MAX_ANONYMOUS_SPEAKERS: raise ValueError('Too many anonymous output channels')
            records[(condition,cid)] = row
        if seen != set(clips): raise ValueError('Incomplete clip cohort')
    return {'manifest':manifest,'records':records,'target_predictions':prediction_count,'missing_asr_jobs':missing_asr,
            'source_files':{str(p):sha(p) for p in folder.iterdir()}}


def write_submission(folder, contract, system_id, title, records):
    folder = Path(folder)
    if folder.exists(): raise FileExistsError('Preserve earlier submissions')
    folder.mkdir(parents=True); hashes = {}
    for condition in CONDITIONS:
        path = folder/(condition+'.jsonl')
        rows = [records[(condition,cid)] for cid in contract['clips']]
        path.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in rows),encoding='utf-8')
        hashes[path.name] = sha(path)
    save(folder/'submission.json', {'protocol':VERSION,'system_id':system_id,'title':title,
        'input_sha256':contract['input_sha256'],'conditions_sha256_lf':contract['conditions_sha256_lf'],'files':hashes})
    return validate_submission(folder,contract)
