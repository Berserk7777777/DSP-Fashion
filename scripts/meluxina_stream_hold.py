"""Export after the current workers exit; retain the existing Slurm allocation.

The verified original batch shell and legacy supervisor stay stopped. This CPU
step does not signal either shell, start generators, or cancel/requeue jobs.
"""
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def worker_alive(pid, start_ticks):
    try:
        tail = Path('/proc/{}/stat'.format(pid)).read_text().rsplit(')', 1)[1].split()
        return tail[19] == start_ticks and tail[0] not in ('Z', 'X')
    except FileNotFoundError:
        return False


def main():
    root = Path(sys.argv[1])
    record = json.loads((root / 'allocation_hold.json').read_text())
    if (os.environ.get('SLURM_JOB_ID') != record['job_id']
            or socket.gethostname().split('.')[0] != record['node'].split('.')[0]):
        raise RuntimeError('Hold record does not match this allocation/node')
    print('Hold policy active: worker completion does not release allocation.', flush=True)
    while any(worker_alive(pid, ticks) for pid, ticks in record['worker_start_ticks'].items()):
        time.sleep(30)
    print('Original production workers exited; exporting existing scores.', flush=True)
    try:
        result = subprocess.run([
            sys.executable, '-u', 'scripts/export_difashion_stream_table.py',
            '--output-root', str(root), '--require-complete',
        ], check=False)
        report = {'export_exit_code': result.returncode}
    except Exception as exc:
        report = {'export_error': str(exc)}
    report.update(time=datetime.datetime.now().astimezone().isoformat(),
                  job_id=record['job_id'], allocation_release_requested=False)
    (root / 'allocation_hold_export.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    print('Retaining allocation until Slurm hard deadline, including on export failure.', flush=True)
    while True:
        time.sleep(60)


if __name__ == '__main__':
    main()
