"""Summarize FashionDPO without mixing OOM mitigations with full-batch runs."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.summarize_online_efficiency import summarize


def collect(root,baseline=None):
    expected=list(range(4))
    if baseline:
        expected=[rank for rank in range(4) if (baseline/('measurements_rank%d.jsonl'%rank)).exists() and
            any(json.loads(s)['status']!='ok' for s in (baseline/('measurements_rank%d.jsonl'%rank)).read_text().splitlines() if s)]
    with contextlib.redirect_stdout(io.StringIO()):summarize(root,4)
    r=json.loads((root/'summary.json').read_text())
    r.update(backbone='FashionDPO',actual_steps=50,scheduler='DDIMScheduler',expected_rank_ids=expected,
        expected_ranks=len(expected),all_ranks_finished=bool(expected) and all((root/('complete_rank%d.json'%rank)).exists() for rank in expected),
        gor='Four jointly generated slots; full-outfit end-to-end runtime; active unmerged LoRA',allocator='expandable_segments:True')
    (root/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(dict(root=str(root),records=r['measurement_records'],complete=r['all_ranks_finished'])),flush=True)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--retry-baseline',type=Path)
    a=p.parse_args();collect(a.root,a.retry_baseline)
