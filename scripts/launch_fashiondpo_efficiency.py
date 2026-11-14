"""Launch FashionDPO only after the completed DualFashion export is verified."""
import datetime
import json
import os
from pathlib import Path
import subprocess

repo=Path('/home/users/u105014/DSP-Fashion');job='5433506'
state=subprocess.check_output(['scontrol','show','job',job,'-o'],universal_newlines=True)
assert 'JobState=RUNNING' in state and 'NodeList=mel2174 ' in state
steps=subprocess.check_output(['squeue','--steps','-j',job,'-h','-o','%i'],universal_newlines=True).split()
assert job+'.30' in steps and job+'.80' not in steps and job+'.60' not in steps
completed=Path('/home/users/u105014/dualfashion-stream-results/online-efficiency-strict28-v1')
assert all((completed/('complete_rank%d.json'%i)).exists() for i in range(4))
assert json.loads((completed/'summary.json').read_text())['measurement_records']==1152
assert job+'.85' not in steps and job+'.86' not in steps,'Previous preflight still active'
root=Path('/home/users/u105014/fashiondpo-stream-results/online-efficiency-control-v2');root.mkdir(parents=True,exist_ok=True)
if (root/'launch.json').exists():raise RuntimeError('Already launched; inspect logs before any restart')
env=os.environ.copy()
for name in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):env.pop(name,None)
with (root/'control.log').open('a') as f:
    process=subprocess.Popen(['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=1','--cpus-per-task=2','--gres=none','--input=none',
        '/project/home/p201573/conda-envs/fashiondpo/bin/python','-u','scripts/control_fashiondpo_efficiency.py'],
        cwd=str(repo),env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
report=dict(pid=process.pid,job_id=job,time=datetime.datetime.now().astimezone().isoformat(),
    control_log=str(root/'control.log'),quality_pool_paused=True,allocation_release_requested=False)
(root/'launch.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
