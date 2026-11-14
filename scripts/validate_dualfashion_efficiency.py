"""Validate measured online budgets and completeness, retaining OOM evidence."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fashion_psp.benchmarks.dualfashion_efficiency_policy import configurations, policy, particle_steps

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('root',type=Path)
p.add_argument('--smoke',action='store_true')
args=p.parse_args()
seen=set()
success=0
for rank in range(4):
    root=args.root
    assert (root/('complete_rank%d.json'%rank)).exists()
    config=json.loads((root/('config_rank%d.json'%rank)).read_text())
    rows=[json.loads(s) for s in (root/('measurements_rank%d.jsonl'%rank)).read_text().splitlines() if s]
    expected=len(config['assigned_tasks'])*len(config['assigned_configs'])*2*config['repeats']
    assert len(rows)==expected,(rank,len(rows),expected)
    for row in rows:
        key=tuple(row[k] for k in ('task_type','task_index','method','multiplier','repeat'))
        assert key not in seen,key
        seen.add(key)
        if row['status']!='ok':
            assert row['status'] in ('oom','skipped_after_config_oom')
            assert row.get('runtime_s') is None
            continue
        success+=1
        items=4 if row['task_type']=='gor' else 1
        assert row['generated_items']==items
        assert row['initial_seeds']==policy(row['method'],row['multiplier'])[0]
        assert row['particle_steps']==particle_steps(*policy(row['method'],row['multiplier']))
        assert row['item_particle_steps']==row['multiplier']*28*items
        assert row['logical_denoise_steps']==28*items
        assert len(row['active_item_batch_by_step'])==28*items
        assert len(row['trace'])==(1 if row['method']=='bon' else 3)*items
        assert row['transformer_microbatch']==0
        assert row['transformer_launches']==28*items
        for field in ('runtime_s','peak_allocated_gib','peak_reserved_gib'):
            assert math.isfinite(row[field]) and row[field]>0
assert success>0,'No successful measurements'
assert len(seen)==(8 if args.smoke else 1152)
print(json.dumps(dict(records=len(seen),successful=success,valid=True)),flush=True)
