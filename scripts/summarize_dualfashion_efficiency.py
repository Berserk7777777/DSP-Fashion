"""Summarize native online timing with explicit expected retry rank identities."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.summarize_online_efficiency import summarize


def collect(root, retry_baseline=None):
    expected=list(range(4))
    if retry_baseline:
        expected=[]
        for rank in range(4):
            path=retry_baseline/('measurements_rank%d.jsonl'%rank)
            if path.exists() and any(json.loads(s)['status']!='ok' for s in path.read_text().splitlines() if s):
                expected.append(rank)
    with contextlib.redirect_stdout(io.StringIO()):
        summarize(root,4)
    report=json.loads((root/'summary.json').read_text())
    report['expected_rank_ids']=expected
    report['expected_ranks']=len(expected)
    report['all_ranks_finished']=bool(expected) and all((root/('complete_rank%d.json'%r)).exists() for r in expected)
    report['backbone']='DualFashion'
    report['gor']='Four autoregressive generated items; runtime is full-outfit total'
    report['allocator']='expandable_segments:True'
    (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(root=str(root),records=report['measurement_records'],
        complete=report['all_ranks_finished'],expected_rank_ids=expected)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--retry-baseline',type=Path)
    args=p.parse_args()
    collect(args.root,args.retry_baseline)
