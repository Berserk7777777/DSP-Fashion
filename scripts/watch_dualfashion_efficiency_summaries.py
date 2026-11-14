"""CPU-only live CSV exports; leave the allocation holder untouched."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path('/home/users/u105014/DSP-Fashion')
BASE=Path('/home/users/u105014/dualfashion-stream-results')
PYTHON='/project/home/p201573/conda-envs/dualfashion/bin/python'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--watch-step',required=True)
    args=parser.parse_args()
    if args.launch:
        env=os.environ.copy()
        for name in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
            env.pop(name,None)
        log=BASE/'online-efficiency-control-v2/summary-watch.log'
        with log.open('a') as f:
            process=subprocess.Popen(['srun','--jobid=5433506','--overlap','--nodes=1','--ntasks=1',
                '--cpus-per-task=1','--gres=none','--input=none',PYTHON,'-u',str(Path(__file__).resolve()),
                '--watch-step',args.watch_step],cwd=str(REPO),env=env,stdin=subprocess.DEVNULL,
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=process.pid,log=str(log),watch_step=args.watch_step)))
        return
    sys.path.insert(0,str(REPO))
    from scripts.summarize_dualfashion_efficiency import collect
    baseline=BASE/'online-efficiency-strict28-v1'
    names=['online-efficiency-strict28-smoke-v2','online-efficiency-strict28-v1',
           'online-efficiency-strict28-microbatch32-v1']
    previous={}
    while True:
        steps=subprocess.check_output(['squeue','--steps','-j','5433506','-h','-o','%i'],universal_newlines=True).split()
        ended=args.watch_step not in steps
        for name in names:
            root=BASE/name
            files=list(root.glob('measurements_rank*.jsonl'))
            state=tuple((str(p),p.stat().st_size) for p in files)+tuple(str(p) for p in root.glob('complete_rank*.json'))
            if not files or not ended and previous.get(name)==state:
                continue
            try:
                report=collect(root,baseline if 'microbatch' in name else None)
                previous[name]=state
            except (ValueError,OSError) as exc:
                print('Retry later: '+str(exc),flush=True)
        if ended:
            print(json.dumps(dict(controller_ended=True,time=datetime.datetime.now().astimezone().isoformat(),
                allocation_release_requested=False,quality_pool_still_paused=True)),flush=True)
            return
        time.sleep(60)


if __name__=='__main__':
    main()
