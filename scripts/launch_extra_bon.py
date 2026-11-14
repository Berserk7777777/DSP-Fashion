"""Save the DualFashion pause state and launch within the existing allocation."""
import datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess

repo=Path('/home/users/u105014/DSP-Fashion')
base=Path('/home/users/u105014/difashion-stream-results')
dual=Path('/home/users/u105014/dualfashion-stream-results/strict28_bon16_psp32')
job='5433506'
info=subprocess.check_output(['scontrol','show','job',job,'-o'],universal_newlines=True)
if 'JobState=RUNNING' not in info or 'NodeList=mel2174 ' not in info:
    raise RuntimeError('Expected existing running four-GPU allocation')
steps=subprocess.check_output(['squeue','--steps','-j',job,'-h','-o','%i'],universal_newlines=True)
if '5433506.60' in steps.split():
    raise RuntimeError('DualFashion GPU workers have not finished pausing')
report=dict(time=datetime.datetime.now().astimezone().isoformat(),reason='User requested supplementary DiFashion BoN3/6/12/24 efficiency and OOM investigation',
    paused_step='5433506.60',allocation_release_requested=False,ranks=[])
for rank in range(4):
    state=json.loads((dual/('worker_state_rank%d.json'%rank)).read_text())
    if state['complete']:
        raise RuntimeError('Expected explicitly paused DualFashion worker state')
    with sqlite3.connect('file:'+str(dual/('metrics_rank%d.sqlite'%rank))+'?mode=ro',uri=True) as db:
        count,metrics=db.execute('SELECT count(*),sum(metric_rows) FROM completed').fetchone()
    report['ranks'].append(dict(rank=rank,candidates=count,metric_rows=metrics))
(dual/'pause_for_extra_bon_20261113.json').write_text(json.dumps(report,indent=2)+'\n')
env=os.environ.copy()
for key in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
    env.pop(key,None)
root=base/'online-efficiency-bon-extra-control'
root.mkdir(exist_ok=True)
command=['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=1','--cpus-per-task=2',
    '--gres=none','--input=none','bash','scripts/meluxina_extra_bon_control.sh']
with (root/'control.log').open('a') as log:
    process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
        cwd=str(repo),env=env,start_new_session=True)
report.update(controller_pid=process.pid,control_log=str(root/'control.log'))
(root/'launch.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
