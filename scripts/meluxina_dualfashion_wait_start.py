"""Wait for user-uploaded checkpoint sizes, then start verified GPU controller.

Run as a one-CPU step in the existing allocation. This never signals holders
or releases the allocation. Hash verification and smoke gate precede production.
"""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    if os.environ.get('SLURM_JOB_ID')!='5433506':
        raise RuntimeError('This switch is authorized only in the existing allocation5433506')
    model=Path('/project/home/p201573/u105014/dualfashion-assets/checkpoint/0057501')
    manifest=json.loads((model/'transfer_manifest.json').read_text(encoding='utf-8-sig'))
    previous=None
    while True:
        pending=[]
        for row in manifest['files']:
            p=model/row['path']
            size=p.stat().st_size if p.is_file() else 0
            if size!=row['bytes']:
                pending.append(dict(path=row['path'],expected_bytes=row['bytes'],current_bytes=size))
        status={'time':datetime.datetime.now().astimezone().isoformat(),'pending':pending}
        if pending!=previous:
            print(json.dumps(status),flush=True)
            previous=pending
        if not pending:
            break
        time.sleep(30)
    print('All uploaded checkpoint sizes match; starting SHA256 verification, smoke and full collection.',flush=True)
    subprocess.check_call(['bash','scripts/meluxina_dualfashion_stream_control.sh'])


if __name__=='__main__':
    main()
