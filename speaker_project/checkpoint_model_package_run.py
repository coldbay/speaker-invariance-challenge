"""Export resumable run metadata without audio, weights or runtime binaries.

Export after the coordinator has stopped. Linux flock prevents a concurrent
export there; on Windows this tool requires a stopped completion snapshot.
"""
import argparse
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile
from model_package_protocol import sha,load,digest,safe_name,parse


def checkpoint(run,package,output):
    run=Path(run).resolve();package=Path(package);output=Path(output)
    lock=(run/'coordinator.lock').open('a')
    try:
        try:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except ImportError:
            raise RuntimeError('Export through the Linux controller environment to enforce a stopped run')
        plan=load(run/'plan.json');completion=load(run/'completion.json')
        if sha(package)!=plan['package_zip_sha256']:raise ValueError('Original package ZIP differs')
        files={}
        for name in ('plan.json','completion.json','package_archive.json'):
            files[name]=run/name
        for pattern in ('package/**/*','committed/*.json','attempts/*/*/sandbox_receipt.json',
                        'attempts/*/*/sandbox_config.json','attempts/*/*/input/request.json',
                        'attempts/*/*/output/*.json','attempts/*/*/*.log'):
            for p in run.glob(pattern):
                if p.is_symlink():raise ValueError('Symlink checkpoint entry')
                if p.is_file():files[p.relative_to(run).as_posix()]=p
        manifest={'version':'notsofar-model-run-checkpoint-v1','official':False,'audio_included':False,
                  'weights_included':False,'runtime_included':False,'plan_sha256':digest(plan),
                  'files':{n:sha(p) for n,p in files.items()},'original_package_sha256':sha(package),
                  'completed_jobs':completion['committed_jobs']}
        import json
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n,p in sorted(files.items()):z.write(p,'run/'+n)
            z.write(package,'model_package.zip');z.writestr('checkpoint_manifest.json',json.dumps(manifest,indent=2))
        return {'zip_sha256':sha(output),'completed_jobs':completion['committed_jobs'],'files':len(files)}
    finally:lock.close()


def restore(archive,output):
    """Operator checkpoint only; validate before extracting or reading code."""
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve existing run')
    output.parent.mkdir(parents=True,exist_ok=True)
    if Path(archive).stat().st_size>64*1024**2:raise ValueError('Checkpoint ZIP too large')
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        with zipfile.ZipFile(archive) as z:
            entries=z.infolist();names=[safe_name(i.filename) for i in entries]
            if len(entries)>20000 or sum(i.file_size for i in entries)>512*1024**2 or len({n.lower() for n in names})!=len(names):raise ValueError('Checkpoint ZIP limits')
            for i in entries:
                if i.is_dir() or i.flag_bits&1 or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG):raise ValueError('Non-regular checkpoint entry')
            if z.getinfo('checkpoint_manifest.json').file_size>8*1024**2:raise ValueError('Checkpoint manifest too large')
            m=parse(z.read('checkpoint_manifest.json').decode())
            if m['version']!='notsofar-model-run-checkpoint-v1' or m['audio_included'] or m['weights_included'] or m['runtime_included']:raise ValueError('Unsupported checkpoint')
            if set(names)!={'checkpoint_manifest.json','model_package.zip',*('run/'+n for n in m['files'])}:raise ValueError('Checkpoint inventory differs')
            for i in entries:
                p=Path(temp)/i.filename;p.parent.mkdir(parents=True,exist_ok=True)
                with z.open(i) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)
            if any(sha(Path(temp)/'run'/n)!=h for n,h in m['files'].items()):raise ValueError('Checkpoint file changed')
            if sha(Path(temp)/'model_package.zip')!=m['original_package_sha256'] or digest(load(Path(temp)/'run/plan.json'))!=m['plan_sha256']:raise ValueError('Checkpoint plan/package changed')
        # Stale units belong to the original controller host, not the restored
        # run. Never send systemctl commands from imported checkpoint metadata.
        for p in (Path(temp)/'run/attempts').glob('*/*/sandbox_config.json'):p.unlink()
        Path(temp).rename(output)
    return {'completed_jobs':m['completed_jobs'],'audio_included':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    create=sub.add_parser('create')
    for n in ('run','package','output'):create.add_argument('--'+n,type=Path,required=True)
    recover=sub.add_parser('restore');recover.add_argument('--archive',type=Path,required=True);recover.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(checkpoint(a.run,a.package,a.output) if a.command=='create' else restore(a.archive,a.output))
