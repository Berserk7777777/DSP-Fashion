"""Export durable DualFashion metrics after completion or before allocation expiry.

Reads transactional SQLite backups, so active generation never needs to stop.
This CPU process cannot cancel, release or otherwise alter the GPU allocation.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time


def atomic_copy(source, destination):
    temporary=destination.with_name(destination.name+'.publishing')
    shutil.copyfile(source,temporary)
    os.replace(temporary,destination)


def snapshot_export(root, template):
    scripts=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.excel-snapshot-',dir=str(root)) as folder:
        snapshot=Path(folder)
        for rank in range(4):
            source=root/('metrics_rank%d.sqlite'%rank)
            with sqlite3.connect('file:'+source.as_posix()+'?mode=ro',uri=True) as db:
                with sqlite3.connect(str(snapshot/source.name)) as backup:
                    db.backup(backup)
        shutil.copyfile(template,snapshot/'excel_layout.xlsx')
        subprocess.run([sys.executable,str(scripts/'export_dualfashion_stream_table.py'),
                        '--output-root',str(snapshot)],check=True)
        status=json.loads((snapshot/'status.json').read_text())
        suffix='' if status['complete'] else '_partial'
        filename='dualfashion_strict28_candidate_metrics'+suffix+'.xlsx'
        command=[sys.executable,str(scripts/'stream_metrics_excel.py'),str(snapshot),
                 '--output',str(snapshot/filename)]
        if not status['complete']:
            command.append('--allow-partial')
        subprocess.run(command,check=True)
        publication=root/'excel-export'
        publication.mkdir(exist_ok=True)
        for name in ('candidate_metrics.csv','excel_verification.json'):
            atomic_copy(snapshot/name,publication/name)
        status['table']=str(publication/'candidate_metrics.csv')
        (snapshot/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        atomic_copy(snapshot/'status.json',publication/'status.json')
        atomic_copy(snapshot/filename,root/filename)
        print('Published '+str(root/filename),flush=True)
        return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--deadline-epoch',type=float,required=True)
    p.add_argument('--poll-seconds',type=int,default=60)
    p.add_argument('--lead-seconds',type=int,default=1200)
    p.add_argument('--once',action='store_true')
    args=p.parse_args()
    root=args.output_root
    root.mkdir(parents=True,exist_ok=True)
    with (root/'excel-export.lock').open('a') as lock:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        partial_exported=False
        while True:
            ready=all((root/('metrics_rank%d.sqlite'%r)).is_file() for r in range(4))
            finished=True
            for rank in range(4):
                state=root/('worker_state_rank%d.json'%rank)
                try:
                    finished &= json.loads(state.read_text())['complete'] is True
                except (OSError,ValueError,KeyError):
                    finished=False
            near_deadline=time.time()>=args.deadline_epoch-args.lead_seconds
            if ready and (finished or args.once or (near_deadline and not partial_exported)):
                status=snapshot_export(root,args.template)
                if status['complete'] or args.once:
                    return
                partial_exported=True
            if time.time()>=args.deadline_epoch-30:
                print('Allocation deadline imminent; last durable export retained.',flush=True)
                return
            time.sleep(args.poll_seconds)


if __name__=='__main__':
    main()
