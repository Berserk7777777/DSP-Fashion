"""Attach the CPU Excel exporter to the already running allocation."""
import json
import os
from pathlib import Path
import re
import subprocess
import time


repo=Path('/home/users/u105014/DSP-Fashion')
base=Path('/home/users/u105014/dualfashion-stream-results')
job='5433506'
job_info=subprocess.check_output(['scontrol','show','job',job,'-o'],universal_newlines=True)
if 'JobState=RUNNING' not in job_info or 'NodeList=mel2174 ' not in job_info:
    raise RuntimeError('Expected existing running allocation on mel2174')
end=re.search(r'\bEndTime=(\S+)',job_info).group(1)
deadline=time.mktime(time.strptime(end,'%Y-%m-%dT%H:%M:%S'))
env=os.environ.copy()
for key in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
    env.pop(key,None)
command=['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=1',
    '--cpus-per-task=2','--gres=none','--input=none',
    '/project/home/p201573/conda-envs/dualfashion/bin/python','-u',
    str(repo/'scripts/watch_dualfashion_excel_export.py'),
    '--output-root',str(base/'strict28_bon16_psp32'),
    '--template',str(repo/'scripts/dualfashion_stream_excel_layout.xlsx'),
    '--deadline-epoch',str(deadline)]
with (base/'excel-watch.log').open('a') as log:
    process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
        cwd=str(repo),env=env,start_new_session=True)
report=dict(pid=process.pid,allocation=job,deadline=end,deadline_epoch=deadline,
    log=str(base/'excel-watch.log'),allocation_release_requested=False)
(base/'excel-watch-launch.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
