"""Bounded code-only ZIP contract. Dependencies are approved by the operator.

Reading a manifest never imports participant code or installs its dependencies.
Weights and an approved Linux runtime are mounted separately, read-only.
"""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

VERSION='notsofar-model-package-preview-v1'
REQUEST_VERSION='notsofar-single-prefix-request-v1'
MAX_PACKAGE_BYTES=16*1024*1024
MAX_RESULT_BYTES=16*1024*1024


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def parse(text):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('Duplicate JSON key')
            d[k]=v
        return d
    def invalid(v):raise ValueError('Non-finite JSON')
    return json.loads(text,object_pairs_hook=pairs,parse_constant=invalid)


def load(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>MAX_RESULT_BYTES:raise ValueError('Expected bounded regular JSON')
    return parse(p.read_text(encoding='utf-8-sig'))


def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(p)


def safe_name(name):
    # Portable ASCII names prevent case aliases, drive names and Windows ADS.
    if not isinstance(name,str) or len(name)>200 or not re.fullmatch(r'[A-Za-z0-9_./-]+',name):raise ValueError('Unsafe package path')
    p=PurePosixPath(name)
    if p.is_absolute() or any(x in ('','..','.') for x in name.split('/')):raise ValueError('Unsafe package path')
    if any(x.split('.')[0].lower() in {'con','prn','aux','nul',*(f'com{i}' for i in range(10)),*(f'lpt{i}' for i in range(10))} for x in p.parts):raise ValueError('Reserved path')
    return name


def validate_package(folder):
    folder=Path(folder)
    if folder.is_symlink():raise ValueError('Symlink package')
    paths={}
    for p in folder.rglob('*'):
        if p.is_symlink() or (not p.is_dir() and not p.is_file()):raise ValueError('Non-regular package entry')
        if p.is_file():paths[safe_name(p.relative_to(folder).as_posix())]=p
    if len(paths)>128 or sum(p.stat().st_size for p in paths.values())>MAX_PACKAGE_BYTES:raise ValueError('Package size limit')
    if len({n.lower() for n in paths})!=len(paths):raise ValueError('Case aliases')
    m=load(folder/'package.json')
    if set(m)!={'protocol','system_id','title','entrypoint','runtime_profile','model_revision','files'}:raise ValueError('Unexpected package metadata')
    if m['protocol']!=VERSION or m['entrypoint']!='predict.py':raise ValueError('Package version or entrypoint differs')
    if not isinstance(m['system_id'],str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',m['system_id']):raise ValueError('Invalid system ID')
    if not isinstance(m['title'],str) or not 1<=len(m['title'])<=160:raise ValueError('Invalid title')
    if m['runtime_profile'] not in ('python312-stdlib','moss-cpu-fp32-v1'):raise ValueError('Unapproved runtime profile')
    if m['model_revision'] is not None and not re.fullmatch('[0-9a-f]{40}',m['model_revision']):raise ValueError('Invalid model revision')
    if not isinstance(m['files'],dict) or set(paths)!={'package.json',*m['files']} or 'predict.py' not in m['files']:raise ValueError('Package inventory differs')
    if any(sha(paths[n])!=d for n,d in m['files'].items()):raise ValueError('Package hash differs')
    return m


def pack_package(folder,output):
    validate_package(folder);output=Path(output)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(folder).rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder).as_posix())
    return sha(output)


def unpack_package(archive,output):
    archive=Path(archive);output=Path(output)
    if archive.stat().st_size>MAX_PACKAGE_BYTES or output.exists():raise ValueError('ZIP too large or destination exists')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='validated-package-') as temp:
        with zipfile.ZipFile(archive) as z:
            infos=z.infolist();names=[safe_name(i.filename) for i in infos]
            if len(infos)>128 or sum(i.file_size for i in infos)>MAX_PACKAGE_BYTES or len({n.lower() for n in names})!=len(names):raise ValueError('ZIP limits/duplicate paths')
            for i in infos:
                mode=i.external_attr>>16
                if i.flag_bits&1 or i.is_dir() or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0,stat.S_IFREG)):raise ValueError('Non-regular ZIP entry')
                p=Path(temp)/i.filename;p.parent.mkdir(parents=True,exist_ok=True)
                with z.open(i) as src,p.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
        m=validate_package(temp)
        Path(temp).rename(output)
    return m


def validate_job_result(row,request):
    if not isinstance(row,dict) or set(row)!={'clip_id','predictions','segments','conversation_offset_seconds'}:raise ValueError('Unexpected job result fields')
    if row['clip_id']!=request['clip_id']:raise ValueError('Wrong clip')
    offset=row['conversation_offset_seconds']
    if type(offset) not in (int,float) or not math.isfinite(offset) or abs(offset-request['conversation_offset_seconds'])>1e-7:raise ValueError('Wrong offset')
    targets={t['segment_id'] for t in request['targets']};seen=set()
    if not isinstance(row['predictions'],list) or len(row['predictions'])!=len(targets):raise ValueError('Incomplete predictions')
    for p in row['predictions']:
        if not isinstance(p,dict) or set(p)!={'segment_id','speaker'}:raise ValueError('Unexpected prediction')
        sid,speaker=p['segment_id'],p['speaker']
        if not isinstance(sid,str) or sid not in targets or sid in seen:raise ValueError('Unknown/duplicate target')
        if speaker is not None and (not isinstance(speaker,str) or speaker not in request['registered_speakers']):raise ValueError('Unregistered speaker')
        seen.add(sid)
    segments=row['segments']
    if segments is not None:
        if not isinstance(segments,list) or len(segments)>10000:raise ValueError('Invalid ASR segments')
        speakers=set()
        for s in segments:
            if not isinstance(s,dict) or set(s)!={'start','end','speaker','text'}:raise ValueError('Unexpected ASR fields')
            if any(type(s[k]) not in (int,float) or not math.isfinite(s[k]) for k in ('start','end')):raise ValueError('Invalid time')
            if not 0<=s['start']<s['end']<=request['input_seconds']+1e-7:raise ValueError('ASR outside audio')
            if not isinstance(s['speaker'],str) or not 1<=len(s['speaker'])<=128 or not isinstance(s['text'],str) or len(s['text'])>100000:raise ValueError('Invalid ASR value')
            speakers.add(s['speaker'])
        if len(speakers)>32:raise ValueError('Too many anonymous speakers')
    return row
