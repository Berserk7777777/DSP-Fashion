"""Validate default DDIM steps, real particle budgets, LoRA and smoke audits."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fashion_psp.benchmarks.benchmark_fashiondpo_online_efficiency import particle_steps,policy


def validate(root,smoke=False):
    seen=set();successful=0
    for rank in range(4):
        assert (root/('complete_rank%d.json'%rank)).is_file()
        config=json.loads((root/('config_rank%d.json'%rank)).read_text())
        assert config['actual_steps']==config['default_steps']==50 and config['scheduler']=='DDIMScheduler'
        rows=[json.loads(s) for s in (root/('measurements_rank%d.jsonl'%rank)).read_text().splitlines() if s]
        assert len(rows)==len(config['assigned_tasks'])*len(config['assigned_configs'])*2*config['repeats']
        for r in rows:
            key=tuple(r[k] for k in ('task_type','task_index','method','multiplier','repeat'))
            assert key not in seen;seen.add(key)
            if r['status']!='ok':
                assert not smoke and r['status'] in ('oom','skipped_after_config_oom')
                assert r.get('runtime_s') is None
                continue
            successful+=1
            items=4 if r['task_type']=='gor' else 1
            assert r['lora_projections']==128 and r['logical_denoise_steps']==50
            assert r['generated_items']==items and len(r['active_item_batch_by_step'])==50
            assert r['initial_seeds']==policy(r['method'],r['multiplier'])[0]
            assert r['particle_steps']==particle_steps(*policy(r['method'],r['multiplier']))==50*r['multiplier']
            assert sum(r['active_item_batch_by_step'])==r['item_particle_steps']==50*r['multiplier']*items
            assert r['unet_microbatch']==0 and r['unet_launches']==50
            assert len(r['trace'])==(1 if r['method']=='bon' else 3)
            for k in ('runtime_s','peak_allocated_gib','peak_reserved_gib'):assert math.isfinite(r[k]) and r[k]>0
        if smoke:
            warm=[json.loads(s) for s in (root/('warmup_rank%d.jsonl'%rank)).read_text().splitlines() if s]
            for kind in ('pfitb','gor'):
                audit=next(r for r in warm if r['method']=='bon' and r['task_type']==kind)
                assert audit['reference_relative_l2']<=.01 and audit['reference_cosine']>=.9999
    assert len(seen)==(24 if smoke else 1152) and successful>0
    print(json.dumps(dict(records=len(seen),successful=successful,valid=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();validate(a.root,a.smoke)
