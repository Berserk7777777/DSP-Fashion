"""Start the online efficiency controller in an existing held GPU allocation."""
import datetime
import json
import os
from pathlib import Path
import subprocess

repo=Path('/home/users/u105014/DSP-Fashion')
base=Path('/home/users/u105014/dualfashion-stream-results')
job='5433506'
state=subprocess.check_output(['scontrol','show','job',job,'-o'],universal_newlines=True)
assert 'JobState=RUNNING' in state and 'NodeList=mel2174 ' in state
steps=subprocess.check_output(['squeue','--steps','-j',job,'-h','-o','%i'],universal_newlines=True).split()
assert job+'.60' not in steps,'Quality-pool inference must stay paused'
assert job+'.30' in steps,'Allocation holder is required'
root=base/'online-efficiency-control-v2'
root.mkdir(exist_ok=True)
launch=root/'launch.json'
if launch.exists():
    raise RuntimeError('Controller already launched; inspect existing state')
env=os.environ.copy()
for name in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
    env.pop(name,None)
with (root/'control.log').open('a') as f:
    process=subprocess.Popen(['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=1',
        '--cpus-per-task=2','--gres=none','--input=none','bash','scripts/meluxina_dualfashion_efficiency_control.sh'],
        cwd=str(repo),env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
report=dict(pid=process.pid,job_id=job,time=datetime.datetime.now().astimezone().isoformat(),
            control_log=str(root/'control.log'),quality_pool_paused=True,allocation_release_requested=False)
launch.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
