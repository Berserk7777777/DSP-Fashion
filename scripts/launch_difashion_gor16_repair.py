"""Launch the user-authorized repair/resume chain in the held allocation."""
import datetime
import json
import os
from pathlib import Path
import subprocess

repo=Path('/home/users/u105014/DSP-Fashion');job='5433506'
root=Path('/home/users/u105014/difashion-stream-results/online-efficiency-gor16-repair-control-v1')
root.mkdir(exist_ok=True)
state=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
assert 'JobState=RUNNING' in state and 'NodeList=mel2174 ' in state
steps=subprocess.check_output(['squeue','--steps','-j',job,'-h','-o','%i'],text=True).split()
assert job+'.30' in steps and job+'.93' not in steps
marker=root/'launch.json'
with marker.open('x') as f:json.dump(dict(status='launching'),f)
env=os.environ.copy()
for n in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):env.pop(n,None)
with (root/'control.log').open('a') as f:
    process=subprocess.Popen(['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=1',
        '--cpus-per-task=2','--gres=none','--input=none',
        '/project/home/p201573/conda-envs/difashion/bin/python','-u','scripts/control_difashion_gor16_repair.py'],
        cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
report=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=process.pid,job_id=job,
            control_log=str(root/'control.log'),expected_measurements=72,
            resume_dualfashion_after_validation=True,allocation_release_requested=False)
marker.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
