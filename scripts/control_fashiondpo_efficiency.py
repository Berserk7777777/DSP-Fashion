"""CPU controller under the already-held allocation. It never cancels jobs."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

REPO=Path('/home/users/u105014/DSP-Fashion')
BASE=Path('/home/users/u105014/fashiondpo-stream-results')
PYTHON='/project/home/p201573/conda-envs/fashiondpo/bin/python'


def main():
    os.chdir(str(REPO));sys.path.insert(0,str(REPO))
    from scripts.summarize_fashiondpo_efficiency import collect
    from scripts.validate_fashiondpo_efficiency import validate
    job=os.environ['SLURM_JOB_ID'];control=BASE/'online-efficiency-control-v2'
    baseline=BASE/'online-efficiency-ddim50-v1';smoke=BASE/'online-efficiency-ddim50-smoke-v2'
    retry=BASE/'online-efficiency-ddim50-microbatch64-v1'
    subprocess.run([PYTHON,'-m','unittest','fashion_psp.benchmarks.test_fashiondpo_online_efficiency'],check=True)
    frozen=Path('/home/users/u105014/dualfashion-stream-results/strict28_bon16_psp32')
    count=0
    for p in frozen.glob('metrics_rank*.sqlite'):
        with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
            protocol=json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
        for name,digest in protocol.get('source_sha256',{}).items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
            count+=1
    assert count
    print('PASS frozen quality sources unchanged: '+str(count),flush=True)
    stop=threading.Event()
    def summaries():
        previous={}
        while not stop.wait(60):
            for root,source in [(smoke,None),(baseline,None),(retry,baseline)]:
                files=list(root.glob('measurements_rank*.jsonl'))
                state=tuple((str(p),p.stat().st_size) for p in files)
                if not files or previous.get(str(root))==state:continue
                try:collect(root,source);previous[str(root)]=state
                except (OSError,ValueError,KeyError) as e:print('Summary retry later: '+str(e),flush=True)
    watcher=threading.Thread(target=summaries,daemon=True);watcher.start()
    env=os.environ.copy()
    for name in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):env.pop(name,None)
    def workers(phase):
        logs=control/phase;logs.mkdir(parents=True,exist_ok=True)
        command=['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=4','--cpus-per-task=16',
            '--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=1','--input=none','--open-mode=append',
            '--output='+str(logs/'rank-%t.log'),'bash','scripts/meluxina_fashiondpo_efficiency_worker.sh',phase]
        subprocess.run(command,env=env,check=True)
    try:
        print('Four-GPU smoke: default 50 DDIM, active LoRA, native reference and online pruning.',flush=True)
        workers('smoke');validate(smoke,True);collect(smoke)
        print('Full benchmark: 1152 records; four task shards; all 16 configurations on every GPU.',flush=True)
        workers('full');validate(baseline);collect(baseline)
        if retry.exists():collect(retry,baseline)
        print('FashionDPO efficiency complete. Quality pools paused; allocation retained until original hard deadline.',flush=True)
    finally:
        stop.set();watcher.join(timeout=2)
        for root,source in [(smoke,None),(baseline,None),(retry,baseline)]:
            if list(root.glob('measurements_rank*.jsonl')):collect(root,source)


if __name__=='__main__':main()
