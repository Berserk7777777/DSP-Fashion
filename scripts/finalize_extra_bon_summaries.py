"""Finish numerical summaries after the supplementary GPU step exits."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path('/home/users/u105014/DSP-Fashion')
BASE=Path('/home/users/u105014/difashion-stream-results')
PYTHON='/project/home/p201573/conda-envs/difashion/bin/python'


def summarize(root,expected):
    sys.path.insert(0,str(REPO))
    from scripts.summarize_online_efficiency import summarize as collect
    with contextlib.redirect_stdout(io.StringIO()):
        collect(root,expected)
    report=json.loads((root/'summary.json').read_text())
    print(json.dumps(dict(root=str(root),records=report['measurement_records'],
        complete=report['all_ranks_finished'],expected_ranks=expected)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch-step',default='5433506.70')
    p.add_argument('--launch',action='store_true')
    args=p.parse_args()
    if args.launch:
        env=os.environ.copy()
        for name in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
            env.pop(name,None)
        log=BASE/'online-efficiency-bon-extra-control/finalizer.log'
        with log.open('a') as f:
            process=subprocess.Popen(['srun','--jobid=5433506','--overlap','--nodes=1','--ntasks=1',
                '--cpus-per-task=1','--gres=none','--input=none',PYTHON,'-u',str(Path(__file__).resolve()),
                '--watch-step',args.watch_step],cwd=str(REPO),env=env,stdin=subprocess.DEVNULL,
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=process.pid,watch_step=args.watch_step,log=str(log))))
        return
    for root in sorted((BASE/'online-efficiency-oom-probes-v1').iterdir()):
        if root.is_dir() and (root/'complete_rank0.json').exists():
            summarize(root,1)
    print('Watching supplementary GPU step; allocation will not be released.',flush=True)
    while True:
        steps=subprocess.check_output(['squeue','--steps','-j','5433506','-h','-o','%i'],universal_newlines=True).split()
        if args.watch_step not in steps:
            break
        time.sleep(60)
    names=('online-efficiency-bon-extra-v1','online-efficiency-bon24-gor-expandable-v1',
        'online-efficiency-bon24-gor-microbatch64-v1','online-efficiency-strict50-v1')
    for name in names:
        root=BASE/name
        if root.exists() and list(root.glob('measurements_rank*.jsonl')):
            summarize(root,4)
    print('All available supplementary summaries exported. Allocation retained.',flush=True)


if __name__=='__main__':
    main()
