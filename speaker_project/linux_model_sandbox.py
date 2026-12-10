"""Linux user-namespace/chroot worker with systemd user cgroup limits.

No host-subprocess fallback. Only the trusted launcher runs before chroot.
Participant code sees package/runtime/model/input read-only and one writable
output directory. This is a research execution backend, not a security audit.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time
import uuid


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial');temp.write_text(json.dumps(value,indent=2),encoding='utf-8');temp.replace(path)


def command(args,**kwargs):
    result=subprocess.run(args,text=True,capture_output=True,**kwargs)
    if result.returncode:raise RuntimeError(str(args[:3])+': '+result.stderr.strip())
    return result


def bind(source,target,readonly=True):
    source=Path(source);target=Path(target)
    if source.is_dir():target.mkdir(parents=True,exist_ok=True)
    else:target.parent.mkdir(parents=True,exist_ok=True);target.touch(exist_ok=True)
    command(['/usr/bin/mount','--bind',str(source),str(target)])
    if readonly:command(['/usr/bin/mount','-o','remount,bind,ro,nosuid',str(target)])


def drop_capabilities():
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(38,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'no_new_privs failed')
    for cap in range(64):
        status=libc.prctl(24,cap,0,0,0)
        if status!=0 and ctypes.get_errno()!=22:raise OSError(ctypes.get_errno(),'capability bounding drop failed')
    class Header(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class Data(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    header=Header(0x20080522,0);data=(Data*2)()
    if libc.capset(ctypes.byref(header),ctypes.byref(data))!=0:raise OSError(ctypes.get_errno(),'capset failed')


def namespace_init(config):
    if sys.platform!='linux' or os.getuid()!=0 or os.getpid()!=1:raise RuntimeError('Need mapped root and a new PID namespace')
    command(['/usr/bin/mount','--make-rprivate','/'])
    root=Path(config['rootfs']);root.mkdir(parents=True,exist_ok=True)
    command(['/usr/bin/mount','-t','tmpfs','-o','size=4m,nosuid,nodev','tmpfs',str(root)])
    for name in ('usr','etc','proc','dev','tmp','input','output','package','runtime','model','sys'):(root/name).mkdir(exist_ok=True)
    for name,target in (('bin','usr/bin'),('sbin','usr/sbin'),('lib','usr/lib'),('lib64','usr/lib64')):
        p=root/name
        if not p.exists():p.symlink_to(target)
    # WSL /usr contains locked driver submounts. Bind only the CPU runtime
    # directories; do not expose WSL drivers, devices, or Windows interop.
    for name in ('bin','sbin','lib/x86_64-linux-gnu','lib/python3.12','lib/python3','share/locale','share/zoneinfo'):
        source=Path('/usr')/name
        if source.exists():bind(source,root/'usr'/name)
    (root/'usr/lib64').mkdir(exist_ok=True)
    (root/'usr/lib64/ld-linux-x86-64.so.2').symlink_to('/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2')
    for name in ('ld.so.cache','ld.so.conf'):
        if Path('/etc',name).exists():bind(Path('/etc',name),root/'etc'/name)
    (root/'etc/passwd').write_text('root:x:0:0:worker:/tmp/home:/bin/false\n',encoding='utf-8')
    (root/'etc/group').write_text('root:x:0:\n',encoding='utf-8')
    (root/'etc/hosts').write_text('127.0.0.1 localhost\n',encoding='utf-8')
    bind(config['package_dir'],root/'package')
    bind(config['input_dir'],root/'input')
    bind(config['output_dir'],root/'output',readonly=False)
    if config.get('runtime_dir'):bind(config['runtime_dir'],root/'runtime')
    if config.get('model_dir'):bind(config['model_dir'],root/'model')
    command(['/usr/bin/mount','-t','tmpfs','-o',f'size={config["limits"]["tmp_bytes"]},nosuid,nodev','tmpfs',str(root/'tmp')])
    command(['/usr/bin/mount','-t','tmpfs','-o','size=16m,nosuid','tmpfs',str(root/'dev')])
    for name in ('null','zero','urandom','random'):bind(Path('/dev',name),root/'dev'/name,readonly=False)
    (root/'dev/shm').mkdir(exist_ok=True)
    command(['/usr/bin/mount','-t','tmpfs','-o','size=64m,nosuid,nodev','tmpfs',str(root/'dev/shm')])
    command(['/usr/bin/mount','-t','proc','-o','ro,nosuid,nodev,noexec','proc',str(root/'proc')])
    (root/'dev/fd').symlink_to('/proc/self/fd')
    command(['/usr/bin/mount','-o','remount,bind,ro,nosuid',str(root)])
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    resource.setrlimit(resource.RLIMIT_FSIZE,(config['limits']['file_bytes'],config['limits']['file_bytes']))
    os.chdir(root);os.chroot('.');os.chdir('/')
    drop_capabilities();os.closerange(3,65536)
    env={'PATH':'/runtime/bin:/usr/bin:/bin','HOME':'/tmp/home','LANG':'C.UTF-8','PYTHONNOUSERSITE':'1',
         'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
         'HF_HOME':'/tmp/hf','NUMBA_CACHE_DIR':'/tmp/numba','OMP_NUM_THREADS':str(config['limits']['cpus']),
         'MKL_NUM_THREADS':str(config['limits']['cpus']),'OPENBLAS_NUM_THREADS':str(config['limits']['cpus'])}
    python='/runtime/bin/python' if config.get('runtime_dir') else '/usr/bin/python3'
    os.execve(python,[python,'-B','-u','/package/predict.py','--request','/input/request.json','--output','/output/result.json'],env)


def properties(unit):
    fields=['ActiveState','SubState','Result','ExecMainStatus','MemoryMax','MemorySwapMax','TasksMax','RuntimeMaxUSec',
            'CPUQuotaPerSecUSec','MemoryPeak','CPUUsageNSec','ControlGroup','InvocationID']
    result=command(['/usr/bin/systemctl','--user','show',unit,'--property='+','.join(fields)])
    return dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)


def output_bytes(folder):
    total=count=0
    for directory,dirs,files in os.walk(folder,followlinks=False):
        for name in dirs+files:
            path=Path(directory)/name
            if path.is_symlink():raise ValueError('Worker output contains symlink')
            count+=1
            if count>64:raise ValueError('Too many worker output files')
            if path.is_file():total+=path.stat().st_size
    return total


def run(config_path):
    if sys.platform!='linux':raise RuntimeError('Linux namespace backend required; no unsafe fallback')
    if any(not shutil.which(name) for name in ('unshare','mount','systemd-run','systemctl')):
        raise RuntimeError('Required namespace/cgroup tools unavailable')
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text());limits=config['limits']
    unit=config['unit']
    if not re.fullmatch(r'nsf-[0-9a-f]{32}',unit):raise ValueError('Invalid controlled service name')
    attempt=Path(config['attempt_dir']);attempt.mkdir(parents=True,exist_ok=True)
    stdout=attempt/'stdout.log';stderr=attempt/'stderr.log';receipt_path=attempt/'sandbox_receipt.json'
    argv=['/usr/bin/systemd-run','--user','--quiet','--unit='+unit,'-p','Type=exec','-p','RemainAfterExit=yes',
          '-p',f'MemoryMax={limits["memory_bytes"]}','-p','MemorySwapMax=0','-p',f'TasksMax={limits["tasks"]}',
          '-p',f'CPUQuota={limits["cpus"]*100}%','-p',f'RuntimeMaxSec={limits["wall_seconds"]}',
          '-p','KillMode=control-group','-p','TimeoutStopSec=2',
          '-p','StandardOutput=append:'+str(stdout),'-p','StandardError=append:'+str(stderr),
          '/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--fork','--net','--ipc','--uts',
          '/usr/bin/python3',str(Path(__file__).resolve()),'_init',str(config_path)]
    started=time.monotonic();status='backend_error';observed={};reason=None
    try:
        command(argv,timeout=15)
        while True:
            observed=properties(unit)
            if observed.get('ActiveState')=='failed':status='failed';break
            if observed.get('SubState')=='exited':
                status='success' if observed.get('ExecMainStatus')=='0' else 'failed';break
            if observed.get('ActiveState') in ('inactive','deactivating'):
                status='failed';reason='worker_stopped';break
            if config.get('stop_file') and Path(config['stop_file']).exists():status='interrupted';break
            if time.monotonic()-started>limits['wall_seconds']+5:status='timeout';break
            if output_bytes(config['output_dir'])>limits['output_bytes']:status='output_limit';break
            if sum(p.stat().st_size for p in (stdout,stderr) if p.exists())>limits['output_bytes']:status='log_limit';break
            time.sleep(.15)
        if observed.get('Result')=='timeout':status='timeout'
        if observed.get('Result')=='oom-kill':status='memory_limit'
        if output_bytes(config['output_dir'])>limits['output_bytes']:status='output_limit'
        if sum(p.stat().st_size for p in (stdout,stderr) if p.exists())>limits['output_bytes']:status='log_limit'
    except Exception as exc:reason=type(exc).__name__+': '+str(exc)
    finally:
        subprocess.run(['/usr/bin/systemctl','--user','stop',unit],capture_output=True,timeout=10)
        subprocess.run(['/usr/bin/systemctl','--user','reset-failed',unit],capture_output=True,timeout=10)
    # The service is stopped before output is consumed by the coordinator.
    result={'version':'notsofar-linux-namespace-execution-v1','unit':unit,'status':status,'reason':reason,
            'elapsed_seconds':time.monotonic()-started,'limits':limits,'observed_cgroup':observed,
            'isolation_backend':'user_mount_pid_network_namespaces_chroot_and_user_cgroup',
            'entrypoint_execution_not_assumed_from_exit_status':True}
    write_json(receipt_path,result)
    print(json.dumps(result,indent=2))
    return 0 if status=='success' else 2


def main():
    if len(sys.argv)==3 and sys.argv[1]=='_init':namespace_init(json.loads(Path(sys.argv[2]).read_text()));return
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);args=p.parse_args()
    sys.exit(run(args.config))


if __name__=='__main__':main()
