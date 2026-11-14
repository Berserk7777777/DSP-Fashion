"""Resume the unchanged strict28 quality pools in the existing allocation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess


def main():
    repo = Path('/home/users/u105014/DSP-Fashion')
    root = Path('/home/users/u105014/dualfashion-stream-results/strict28_bon16_psp32')
    efficiency = Path('/home/users/u105014/fashiondpo-stream-results')
    validation = json.loads((efficiency/'efficiency_export_archive_20261113.json').read_text())
    assert validation['validated'] and validation['successful_unique_keys'] == 1152
    assert Path(validation['archive']).is_file()
    job = '5433506'
    state = subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
    assert 'JobState=RUNNING' in state and 'NodeList=mel2174 ' in state
    steps = subprocess.check_output(['squeue','--steps','-j',job,'-h','-o','%i'],text=True).split()
    assert job+'.30' in steps
    assert not set(steps).intersection(job+'.'+s for s in ('60','80','88','90'))
    counts = []
    saved_protocol = None
    for rank in range(4):
        with sqlite3.connect('file:'+str(root/('metrics_rank%d.sqlite'%rank))+'?mode=ro',uri=True) as db:
            assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
            protocol = json.loads(db.execute('SELECT json FROM protocol').fetchone()[0])
            if saved_protocol is not None:
                assert protocol == saved_protocol
            saved_protocol = protocol
            counts.append(dict(rank=rank,candidates=db.execute('SELECT count(*) FROM completed').fetchone()[0],
                               metric_rows=db.execute('SELECT count(*) FROM scores').fetchone()[0]))
    assert saved_protocol['actual_steps'] == 28 and saved_protocol['groups'] == [0,1,2]
    assert saved_protocol['seed_batch_size'] == 4
    for name,digest in saved_protocol['source_sha256'].items():
        assert hashlib.sha256((repo/name).read_bytes()).hexdigest() == digest, name
    for a in saved_protocol['assets']:
        p = Path(a['path']); st = p.stat()
        assert st.st_size == a['bytes'] and st.st_mtime_ns == a['mtime_ns'], str(p)
    marker = root/'resume_quality_20261113.json'
    with marker.open('x') as f:
        json.dump(dict(status='launching',time=datetime.datetime.now().astimezone().isoformat(),
                       preserved_counts=counts,allocation_release_requested=False),f,indent=2)
    env = os.environ.copy()
    for k in ('SLURM_CPUS_PER_TASK','SLURM_TRES_PER_TASK'):
        env.pop(k,None)
    command = ['srun','--jobid='+job,'--overlap','--nodes=1','--ntasks=4','--cpus-per-task=16',
               '--gpus-per-task=1','--gpu-bind=single:1','--kill-on-bad-exit=1','--input=none',
               '--open-mode=append','--output='+str(root/'resume-20261113-rank-%t.log'),
               'env','DUAL_STREAM_OUTPUT='+str(root),'bash','scripts/meluxina_dualfashion_stream_worker.sh']
    with (root/'resume-20261113-control.log').open('a') as log:
        process = subprocess.Popen(command,cwd=repo,env=env,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    report = dict(status='launched',pid=process.pid,job_id=job,
                  time=datetime.datetime.now().astimezone().isoformat(),command=command,
                  preserved_counts=counts,allocation_release_requested=False,
                  expected_candidates=317808,expected_metric_rows=3442920,
                  excel_watcher='existing CPU step .62 continues; do not restart legacy batch/supervisor')
    marker.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
