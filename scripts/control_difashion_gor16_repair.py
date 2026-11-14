"""Complete missing DiFashion GOR16 timings, then resume frozen DualFashion."""
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import zipfile

REPO=Path('/home/users/u105014/DSP-Fashion')
BASE=Path('/home/users/u105014/difashion-stream-results')
DUAL=Path('/home/users/u105014/dualfashion-stream-results/strict28_bon16_psp32')
CONTROL=BASE/'online-efficiency-gor16-repair-control-v1'
PYTHON='/project/home/p201573/conda-envs/difashion/bin/python'
JOB='5433506'
FIELDS=('task_type','task_index','method','multiplier','repeat')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def atomic(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    os.replace(temporary,path)


def rows(root,prefix='measurements'):
    result=[]
    for p in sorted(root.glob(prefix+'_rank*.jsonl')):
        for line in p.read_text().splitlines():
            try: result.append(json.loads(line))
            except ValueError: continue  # A concurrent writer may not have flushed its last line.
    return result


def key(r):
    return tuple(r[k] for k in FIELDS)


def sources():
    original=json.loads((BASE/'online-efficiency-strict50-v1/config_rank0.json').read_text())
    extra=json.loads((BASE/'online-efficiency-bon24-gor-expandable-v1/config_rank0.json').read_text())
    for contract in (original,extra):
        for n,h in contract['sources'].items():
            assert hashlib.sha256((REPO/n).read_bytes()).hexdigest()==h,n
    with sqlite3.connect('file:'+str(DUAL/'metrics_rank0.sqlite')+'?mode=ro',uri=True) as db:
        quality=json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
    for n,h in quality['source_sha256'].items():
        assert hashlib.sha256((REPO/n).read_bytes()).hexdigest()==h,n
    return quality


def collect(root):
    sys.path.insert(0,str(REPO))
    from scripts.summarize_online_efficiency import summarize
    with contextlib.redirect_stdout(io.StringIO()):
        summarize(root,4)
    rs=rows(root)
    print(json.dumps(dict(time=now(),root=root.name,records=len(rs),
                         statuses={s:sum(r['status']==s for r in rs) for s in sorted({r['status'] for r in rs})})),flush=True)


def validate(root,cap):
    assert all((root/('complete_rank%d.json'%i)).is_file() for i in range(4))
    rs=rows(root)
    assert len(rs)==len({key(r) for r in rs})
    for r in rs:
        if r['status']!='ok':
            assert r['status'] in ('oom','skipped_after_config_oom')
            continue
        assert r['task_type']=='gor' and r['method'] in ('psp','dsp') and r['multiplier']==16
        assert r['initial_seeds']==(32 if r['method']=='psp' else 24)
        assert r['particle_steps']==800 and r['item_particle_steps']==3200
        assert len(r['active_item_batch_by_step'])==r['logical_unet_calls']==50
        assert sum(r['active_item_batch_by_step'])==3200
        assert r['unet_microbatch']==cap and r['unet_launches']==12800//cap
        assert [x['step'] for x in r['trace']]==([13,24,50] if r['method']=='psp' else [13,37,50])
        assert r['allocator']=='expandable_segments:True'
        for field in ('runtime_s','peak_allocated_gib','peak_reserved_gib'):
            assert math.isfinite(r[field]) and r[field]>0
    return {key(r):r for r in rs if r['status']=='ok'}


def main():
    os.chdir(REPO)
    assert os.environ.get('SLURM_JOB_ID')==JOB
    quality=sources()
    steps=subprocess.check_output(['squeue','--steps','-j',JOB,'-h','-o','%i'],text=True).split()
    assert JOB+'.30' in steps and JOB+'.93' not in steps
    for rank in range(4):
        state=json.loads((DUAL/('worker_state_rank%d.json'%rank)).read_text())
        assert not state['complete'] and state['time']>='2026-11-14'
    baseline=rows(BASE/'online-efficiency-strict50-v1')
    missing={key(r) for r in baseline if r['status']!='ok'}
    assert len(missing)==72 and {(k[0],k[2],k[3]) for k in missing}=={('gor','psp',16),('gor','dsp',16)}
    expected_tasks={k[1] for k in missing}
    assert len(expected_tasks)==12
    # Existing cap64 audit used the same immutable forward wrapper and conditioning.
    audit=json.loads((BASE/'online-efficiency-oom-probes-v1/bon24-microbatch64/microbatch_verification.json').read_text())
    assert audit['first_forward_cosine']>=.9999 and audit['first_forward_relative_l2']<=.01
    print('PASS immutable sources, paused four-rank checkpoints, 72 missing keys and existing microbatch audit.',flush=True)
    env=os.environ.copy()
    for n in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):env.pop(n,None)
    repaired={};roots=[]
    for cap in (64,32):
        if missing<=repaired.keys():break
        methods=','.join(sorted({k[2] for k in missing-repaired.keys()}))
        root=BASE/('online-efficiency-gor16-microbatch%d-v1'%cap)
        root.mkdir(exist_ok=True);roots.append(root)
        logs=CONTROL/('microbatch%d'%cap);logs.mkdir(exist_ok=True)
        command=['srun','--jobid='+JOB,'--overlap','--nodes=1','--ntasks=4','--cpus-per-task=16',
                 '--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=1','--input=none',
                 '--open-mode=append','--output='+str(logs/'rank-%t.log'),
                 'bash','scripts/meluxina_difashion_gor16_repair_worker.sh',str(cap),str(root),methods]
        print('START '+json.dumps(dict(cap=cap,methods=methods,expected_missing=len(missing-repaired.keys()),time=now())),flush=True)
        process=subprocess.Popen(command,env=env)
        while process.poll() is None:
            time.sleep(30)
            if list(root.glob('measurements_rank*.jsonl')):collect(root)
        assert process.returncode==0,process.returncode
        collect(root)
        got=validate(root,cap)
        assert set(got)<=missing
        for k,r in got.items():repaired.setdefault(k,r)
    assert set(repaired)==missing,'OOM repair incomplete; refusing to resume quality collection as completed'
    completed=[r for r in baseline if r['status']=='ok']+list(repaired.values())
    extra=rows(BASE/'online-efficiency-bon-extra-v1')
    bon24=rows(BASE/'online-efficiency-bon24-gor-expandable-v1')
    completed += [r for r in extra if r['status']=='ok']+[r for r in bon24 if r['status']=='ok']
    assert len(completed)==len({key(r) for r in completed})==1152
    report=dict(time=now(),validated=True,repaired_records=72,successful_unique_keys=1152,
                methods=['gor PSP16 /32 initial seeds','gor DSP16 /24 initial seeds'],
                repair_roots=[str(p) for p in roots],original_results_preserved=True,
                unchanged_particle_budget=True,allocation_release_requested=False)
    atomic(CONTROL/'validation.json',report)
    archive=BASE/'difashion_gor16_oom_repair_20261114.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for root in roots:
            for p in sorted(root.rglob('*')):
                if p.is_file():z.write(p,str(p.relative_to(BASE)))
        for p in [CONTROL/'validation.json',Path(__file__),REPO/'scripts/meluxina_difashion_gor16_repair_worker.sh']:
            z.write(p,'provenance/'+p.name)
    report.update(archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    atomic(CONTROL/'validation.json',report)
    print('PASS all 72 repaired records and 1152 unique successful suite keys; numerical summaries and archive exported.',flush=True)
    # Restore only after the measured records and frozen contracts pass validation.
    sources()
    for a in quality['assets']:
        st=Path(a['path']).stat();assert st.st_size==a['bytes'] and st.st_mtime_ns==a['mtime_ns'],a['path']
    steps=subprocess.check_output(['squeue','--steps','-j',JOB,'-h','-o','%i'],text=True).split()
    assert JOB+'.30' in steps and JOB+'.93' not in steps
    log=DUAL/'resume-after-oom-20261114-control.log'
    with log.open('a') as f:
        process=subprocess.Popen(['srun','--jobid='+JOB,'--overlap','--nodes=1','--ntasks=4','--cpus-per-task=16',
            '--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=1','--input=none','--open-mode=append',
            '--output='+str(DUAL/'resume-after-oom-20261114-rank-%t.log'),
            'env','DUAL_STREAM_OUTPUT='+str(DUAL),'bash','scripts/meluxina_dualfashion_stream_worker.sh'],
            env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    resumed=dict(time=now(),pid=process.pid,validation=str(CONTROL/'validation.json'),
                 allocation_release_requested=False,quality_protocol_unchanged=True)
    atomic(DUAL/'resume_after_oom_20261114.json',resumed)
    print('DUALFASHION_RESUMED '+json.dumps(resumed),flush=True)
    # Keep the supervising CPU step alive until its GPU child ends; the independent
    # holder still retains the allocation, even when collection finishes early.
    result=process.wait()
    print('DualFashion workers exited: '+str(result)+'; allocation holder unchanged.',flush=True)


if __name__=='__main__':
    main()
