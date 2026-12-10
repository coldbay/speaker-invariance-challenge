"""Public-only operator coordinator. Execute this trusted controller in Linux.

No participant import, dependency installation or direct-host fallback. Every
attempt starts a new namespace/cgroup. Only stopped, validated outputs commit.
"""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
import subprocess
import uuid
import wave

from model_package_protocol import (REQUEST_VERSION,sha,digest,load,save,
                                    unpack_package,validate_package,validate_job_result)
import linux_model_sandbox


DEFAULT_LIMITS={'memory_bytes':8*1024**3,'tasks':128,'cpus':4,'wall_seconds':900,
                'tmp_bytes':512*1024**2,'file_bytes':16*1024**2,'output_bytes':32*1024**2}


def public_plan(inputs,conditions):
    rows=[json.loads(l) for l in Path(inputs).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    variants=[json.loads(l) for l in Path(conditions).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if not rows or any(r['split']!='public_candidate' for r in rows):raise ValueError('Public inputs only; private execution is disabled')
    by_id={r['clip_id']:r for r in rows}
    if len(by_id)!=len(rows):raise ValueError('Duplicate clip')
    allowed={f'pad{i:04d}ms_fwd' for i in range(0,4001,500)}|{'pad0000ms_rev'}
    keys={(v['condition'],v['clip_id']) for v in variants}
    if len(keys)!=len(variants) or keys!={(c,cid) for c in allowed for cid in by_id}:raise ValueError('Incomplete conditions')
    planned=[];base=Path(conditions).resolve().parent
    for v in variants:
        r=by_id[v['clip_id']]
        if any(set(t)!={'segment_id','start','end'} for t in r['segments']) or any(set(t)!={'segment_id','start','end'} for t in v['targets']):raise ValueError('Targets must not contain answers')
        p=(base/v['audio']).resolve()
        if not p.is_relative_to(base) or p.is_symlink() or sha(p)!=v['input_wav_sha256']:raise ValueError('Input audio differs or escapes data directory')
        with wave.open(str(p),'rb') as w:
            if (w.getnchannels(),w.getframerate(),w.getsampwidth())!=(1,16000,2):raise ValueError('Expected mono 16k PCM16')
            seconds=w.getnframes()/w.getframerate()
        targets=[dict(t) for t in v['targets']]
        if {t['segment_id'] for t in targets}!={t['segment_id'] for t in r['segments']} or len(targets)!=len(r['segments']):raise ValueError('Targets differ')
        for original,target in zip(r['segments'],targets):
            if target['segment_id']!=original['segment_id'] or any(abs(target[k]-original[k]-v['conversation_offset_seconds'])>1e-7 for k in ('start','end')):raise ValueError('Target times differ')
        enroll=[{k:e[k] for k in ('speaker','start','end')} for e in v['enrollment_intervals']]
        speakers=sorted(r['registered_speakers'])
        if any(e['speaker'] not in speakers or not 0<=e['start']<e['end']<=v['conversation_offset_seconds'] for e in enroll):raise ValueError('Invalid enrollment')
        request={'protocol':REQUEST_VERSION,'clip_id':v['clip_id'],'condition':v['condition'],'audio':'/input/audio.wav',
                 'audio_sha256':sha(p),'input_seconds':seconds,'registered_speakers':speakers,
                 'enrollment_intervals':enroll,'targets':targets,'conversation_offset_seconds':v['conversation_offset_seconds']}
        planned.append({'key':v['condition']+'__'+v['clip_id'],'audio':str(p),'request':request})
    return planned


def verify_inventory(root,receipt):
    """Operator-generated inventory, not a participant approval declaration."""
    info=load(receipt);root=Path(root).resolve()
    if info.get('version') not in ('operator-approved-tree-v1','operator-approved-tree-v2') or not isinstance(info.get('files'),dict):raise ValueError('Approved artifact inventory required')
    paths=list(root.rglob('*'))
    links={p.relative_to(root).as_posix():str(p.readlink()) for p in paths if p.is_symlink()}
    if links!=info.get('symlinks',{}):raise ValueError('Artifact symlinks differ')
    if any(not (root/n).resolve().is_relative_to(root) for n in links):raise ValueError('Artifact symlink leaves approved tree')
    actual={p.relative_to(root).as_posix() for p in paths if not p.is_symlink() and p.is_file()}
    if actual!=set(info['files']):raise ValueError('Artifact inventory differs')
    for name,expected in info['files'].items():
        p=root/name
        if not p.resolve().is_relative_to(root) or sha(p)!=expected:raise ValueError('Approved artifact changed')
    return sha(receipt)


def execute(args):
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    # Linux flock is released after coordinator failure; committed jobs survive.
    with (root/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return execute_locked(args,root)


def execute_locked(args,root):
    if args.max_new_jobs is not None and args.max_new_jobs<0:raise ValueError('Invalid job limit')
    package=root/'package'
    archive_sha=sha(args.package)
    if package.exists():
        if load(root/'package_archive.json')!={'sha256':archive_sha}:raise ValueError('Package ZIP changed')
        manifest=validate_package(package)
    else:
        manifest=unpack_package(args.package,package)
        save(root/'package_archive.json',{'sha256':archive_sha})
    # ZIP bytes are bound even if an existing extracted directory is present.
    if manifest['runtime_profile']=='python312-stdlib':
        if args.runtime or args.model:raise ValueError('Stdlib profile must not mount extra artifacts')
    elif not (args.runtime and args.runtime_inventory and args.model and args.model_inventory):raise ValueError('Approved runtime/model required')
    runtime_id=verify_inventory(args.runtime,args.runtime_inventory) if args.runtime else None
    model_id=verify_inventory(args.model,args.model_inventory) if args.model else None
    if args.model and load(Path(args.model)/'download_manifest.json')['revision']!=manifest['model_revision']:raise ValueError('Model revision differs')
    planned=public_plan(args.inputs,args.conditions)
    limits=dict(DEFAULT_LIMITS);limits['wall_seconds']=args.wall_seconds;limits['memory_bytes']=args.memory_mb*1024**2
    limits['cpus']=args.cpus
    if not 1<=args.wall_seconds<=3600 or not 64<=args.memory_mb<=8192 or not 1<=args.cpus<=4:raise ValueError('Unapproved resource limits')
    source_hashes={p.name:sha(p) for p in [Path(__file__),Path(linux_model_sandbox.__file__),Path(__file__).with_name('model_package_protocol.py')]}
    plan={'version':'notsofar-isolated-public-run-v1','package_zip_sha256':archive_sha,'package_manifest':manifest,
          'inputs_sha256':sha(args.inputs),'conditions_sha256':sha(args.conditions),'runtime_inventory_sha256':runtime_id,
          'model_inventory_sha256':model_id,'limits':limits,'source_hashes':source_hashes,
          'jobs':[{'key':j['key'],'request_sha256':digest(j['request'])} for j in planned],
          'python_version':sys.version,'official':False,'private_data_allowed':False}
    plan_path=root/'plan.json'
    if plan_path.exists() and load(plan_path)!=plan:raise ValueError('Resume mismatch; use a new output directory')
    save(plan_path,plan);signature=digest(plan);committed=0;new=0;failures=[]
    # A killed controller may leave its service alive until RuntimeMaxSec.
    # Stop only this run's recorded units before retrying uncommitted jobs.
    import re
    for old_config in (root/'attempts').glob('*/*/sandbox_config.json'):
        old=load(old_config);unit=old.get('unit','')
        if not re.fullmatch(r'nsf-[0-9a-f]{32}',unit):raise ValueError('Invalid recorded unit')
        subprocess.run(['/usr/bin/systemctl','--user','stop',unit],capture_output=True,timeout=10)
        subprocess.run(['/usr/bin/systemctl','--user','reset-failed',unit],capture_output=True,timeout=10)
    for index,job in enumerate(planned):
        # Numeric directories do not allow participant IDs to become host paths.
        commit=root/'committed'/f'{index:04d}.json'
        if commit.exists():
            old=load(commit)
            if old['plan_sha256']!=signature or old['request_sha256']!=digest(job['request']) or digest(old['result'])!=old['result_sha256']:raise ValueError('Committed result changed')
            receipt=root/old['sandbox_receipt']
            if not receipt.resolve().is_relative_to(root) or sha(receipt)!=old['sandbox_receipt_sha256'] or load(receipt)['status']!='success':raise ValueError('Commit execution receipt differs')
            validate_job_result(old['result'],job['request']);committed+=1;continue
        if (root/'STOP').exists() or (args.max_new_jobs is not None and new>=args.max_new_jobs):break
        attempt=root/'attempts'/f'{index:04d}'/uuid.uuid4().hex
        for name in ('input','output','rootfs'):(attempt/name).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(job['audio'],attempt/'input/audio.wav');save(attempt/'input/request.json',job['request'])
        if sha(attempt/'input/audio.wav')!=job['request']['audio_sha256']:raise ValueError('Staged audio differs')
        config={'unit':'nsf-'+uuid.uuid4().hex,'attempt_dir':str(attempt),'rootfs':str(attempt/'rootfs'),
                'package_dir':str(package),'input_dir':str(attempt/'input'),'output_dir':str(attempt/'output'),
                'runtime_dir':str(args.runtime.resolve()) if args.runtime else None,'model_dir':str(args.model.resolve()) if args.model else None,
                'stop_file':str(root/'STOP'),'limits':limits}
        save(attempt/'sandbox_config.json',config)
        linux_model_sandbox.run(attempt/'sandbox_config.json');new+=1
        receipt=attempt/'sandbox_receipt.json';status=load(receipt)['status']
        # Never parse participant output while its processes are still alive.
        try:
            if status!='success':raise ValueError('sandbox_'+status)
            result=validate_job_result(load(attempt/'output/result.json'),job['request'])
            save(commit,{'plan_sha256':signature,'request_sha256':digest(job['request']),'result':result,'result_sha256':digest(result),
                         'sandbox_receipt':receipt.relative_to(root).as_posix(),'sandbox_receipt_sha256':sha(receipt)})
            committed+=1
            (attempt/'input/audio.wav').unlink() # Rebuildable from its pinned source.
        except (ValueError,OSError,KeyError,TypeError) as exc:
            failures.append({'job_index':index,'reason':str(exc),'attempt':attempt.relative_to(root).as_posix()})
            break
        print('Committed',committed,'/',len(planned),flush=True)
    result={'version':plan['version'],'official':False,'committed_jobs':committed,'planned_jobs':len(planned),
            'new_attempts':new,'complete':committed==len(planned),'failures':failures,'stop_requested':(root/'STOP').exists(),
            'partial_results_are_not_rankable':True,'private_model_inference_performed':False}
    save(root/'completion.json',result);print(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','inputs','conditions','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('runtime','runtime-inventory','model','model-inventory'):p.add_argument('--'+name,type=Path)
    p.add_argument('--max-new-jobs',type=int);p.add_argument('--wall-seconds',type=int,default=900)
    p.add_argument('--memory-mb',type=int,default=8192);p.add_argument('--cpus',type=int,default=4)
    args=p.parse_args();r=execute(args)
    if r['failures']:sys.exit(2)


if __name__=='__main__':main()
