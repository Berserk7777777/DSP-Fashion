"""Reject invalid supplementary smoke observations before production."""
import json
import math
from pathlib import Path

root=Path('/home/users/u105014/difashion-stream-results/online-efficiency-bon-extra-smoke-v1')
for rank,multiplier in enumerate((3,6,12,24)):
    state=json.loads((root/('complete_rank%d.json'%rank)).read_text())
    assert state['complete'] and state['measurement_records']==2
    config=json.loads((root/('config_rank%d.json'%rank)).read_text())
    assert config['task_indices']==[474] and config['actual_unet_launches']==50
    rows=[json.loads(s) for s in (root/('measurements_rank%d.jsonl'%rank)).read_text().splitlines() if s]
    assert len(rows)==2 and any(r['status']=='ok' for r in rows)
    for r in rows:
        assert r['method']=='bon' and r['multiplier']==multiplier
        if r['status']!='ok':
            assert r['status'] in ('oom','skipped_after_config_oom')
            continue
        assert r['unet_launches']==50 and r['initial_seeds']==multiplier
        assert r['particle_steps']==50*multiplier
        assert r['item_particle_steps']==50*multiplier*(4 if r['task_type']=='gor' else 1)
        assert math.isfinite(r['runtime_s']) and r['runtime_s']>0
        assert r['peak_reserved_gib']>=r['peak_allocated_gib']>0
print('PASS strict50 BoN supplementary smoke: nested seed counts, actual budgets, valid timings/memory.',flush=True)
