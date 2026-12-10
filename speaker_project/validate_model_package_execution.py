"""Trusted Linux integration checks against Public audio; no model claims."""
import argparse
import copy
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from model_package_protocol import VERSION,sha,save,load,pack_package
from run_model_package import execute,public_plan

FIXTURE='''import argparse,json,os,socket,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--request');p.add_argument('--output');a=p.parse_args()
r=json.loads(Path(a.request).read_text());mode=json.loads(Path('/package/config.json').read_text())['mode']
Path('/output/started.json').write_text('{}')
if mode=='exit':raise SystemExit(7)
if mode=='timeout':time.sleep(60)
if mode=='slow':time.sleep(1.5)
if mode=='memory':allocation=bytearray(300*1024*1024)
if mode=='oversize':Path('/output/too_large.bin').write_bytes(bytes(17*1024*1024))
probe={}
for name in ('/input/request.json','/package/config.json'):
 try:
  with open(name,'ab'):pass
  probe[name]=False
 except OSError:probe[name]=True
probe['host_hidden']=not Path('/mnt/c/Users/jbh39').exists()
probe['interfaces']=socket.if_nameindex()
s=socket.socket();s.settimeout(.5)
try:s.connect(('1.1.1.1',443));probe['network_blocked']=False
except OSError:probe['network_blocked']=True
probe['proc_pids']=[p.name for p in Path('/proc').iterdir() if p.name.isdigit()]
probe['privileges']=[l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith(('CapEff','CapBnd','NoNewPrivs'))]
Path('/output/isolation_probe.json').write_text(json.dumps(probe))
result={'clip_id':r['clip_id'],'conversation_offset_seconds':r['conversation_offset_seconds'],
 'predictions':[{'segment_id':t['segment_id'],'speaker':None} for t in r['targets']],'segments':None}
if mode=='invalid':result['predictions']=[]
Path(a.output).write_text(json.dumps(result))
'''


def package(root,mode):
    folder=root/('fixture_'+mode);folder.mkdir()
    (folder/'predict.py').write_text(FIXTURE);save(folder/'config.json',{'mode':mode})
    save(folder/'package.json',{'protocol':VERSION,'system_id':'execution_test_fixture','title':'Execution test fixture (not a model)',
        'entrypoint':'predict.py','runtime_profile':'python312-stdlib','model_revision':None,'files':{p.name:sha(p) for p in folder.iterdir()}})
    archive=root/('fixture_'+mode+'.zip');pack_package(folder,archive);return archive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','conditions','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
    args=SimpleNamespace(package=package(root,'normal'),inputs=a.inputs,conditions=a.conditions,output=root/'complete_fixture_run',
        runtime=None,runtime_inventory=None,model=None,model_inventory=None,max_new_jobs=3,wall_seconds=15,memory_mb=128,cpus=1)
    checks={};first=execute(args);assert first['committed_jobs']==3 and not first['complete']
    before={p.name:sha(p) for p in (args.output/'committed').glob('*.json')}
    args.max_new_jobs=None;second=execute(args);assert second['complete'] and second['new_attempts']==second['planned_jobs']-3
    checks['chunk_resume_preserved_first_commits']=all(sha(args.output/'committed'/n)==s for n,s in before.items())
    third=execute(args);checks['complete_resume_runs_no_jobs']=third['new_attempts']==0
    probes=list((args.output/'attempts').glob('*/*/output/isolation_probe.json'))
    for path in probes:
        v=load(path)
        assert v['/input/request.json'] and v['/package/config.json'] and v['host_hidden'] and v['network_blocked']
        assert v['interfaces']==[[1,'lo']] and v['proc_pids']==['1']
        assert 'CapEff:\t0000000000000000' in v['privileges'] and 'CapBnd:\t0000000000000000' in v['privileges'] and 'NoNewPrivs:\t1' in v['privileges']
    checks['actual_isolated_jobs_verified']=len(probes)
    for mode,wall,memory in [('exit',15,128),('invalid',15,128),('timeout',2,128),('memory',15,64),('oversize',15,128)]:
        trial=copy.copy(args);trial.package=package(root,mode);trial.output=root/('failure_'+mode);trial.max_new_jobs=1
        trial.wall_seconds=wall;trial.memory_mb=memory
        r=execute(trial);assert r['failures'] and not list((trial.output/'committed').glob('*.json'))
        checks['failure_'+mode]=r['failures'][0]
    slow=copy.copy(args);slow.package=package(root,'slow');slow.output=root/'interrupt_resume';slow.max_new_jobs=1
    def interrupt():
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            if list((slow.output/'attempts').glob('*/*/output/started.json')):
                (slow.output/'STOP').write_text('operator stop');return
            time.sleep(.05)
        raise AssertionError('Worker did not start')
    thread=threading.Thread(target=interrupt);thread.start();stopped=execute(slow);thread.join()
    assert stopped['failures'][0]['reason']=='sandbox_interrupted' and stopped['committed_jobs']==0
    (slow.output/'STOP').unlink();resumed=execute(slow)
    checks['interrupted_attempt_not_committed_and_retry_success']=resumed['committed_jobs']==1
    # Same package/code/limits, but corrupted committed output must not resume.
    commit=slow.output/'committed/0000.json';original=commit.read_bytes();v=load(commit);v['result']['predictions'][0]['speaker']='A';save(commit,v)
    try:execute(slow)
    except ValueError:checks['tampered_commit_rejected']=True
    else:raise AssertionError('Tampered commit accepted')
    commit.write_bytes(original)
    rows=[json.loads(l) for l in a.inputs.read_text().splitlines() if l.strip()];rows[0]['split']='private_candidate'
    private=root/'private_guard.jsonl';private.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    try:public_plan(private,a.conditions)
    except ValueError:checks['private_input_rejected_before_execution']=True
    else:raise AssertionError('Private input accepted')
    save(root/'integration_checks.json',{'official':False,'fixture_is_not_a_comparison_model':True,'checks':checks})
    print('All isolation, failure and resume integration checks passed',flush=True)


if __name__=='__main__':main()
