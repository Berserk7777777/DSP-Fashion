"""Policy and durable-export checks; no weights or generated image files."""
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from fashion_psp.experiments.dualfashion_stream_schedule import POLICY, required_steps, seeds
from scripts.export_dualfashion_stream_table import export


class StreamTests(unittest.TestCase):
    def test_guided_batch_and_real_flow_scheduler_match_serial(self):
        try:
            import torch
            from diffusers import FlowMatchEulerDiscreteScheduler
        except ImportError:
            self.skipTest('Run scheduler/batch test in DualFashion environment with torch and diffusers')
        from types import SimpleNamespace
        from fashion_psp.benchmarks.benchmark_dualfashion_parallel_search import batched_velocity
        class ToyTransformer:
            dtype=torch.float32
            def __call__(self,hidden_states,timestep,encoder_hidden_states,**unused):
                condition=encoder_hidden_states.mean(dim=(1,2)).reshape(-1,1,1,1)
                return (hidden_states*.125+condition*.25+timestep.reshape(-1,1,1,1)*.00001,)
        pipe=SimpleNamespace(transformer=ToyTransformer())
        args=SimpleNamespace(text_guidance_scale=8.,context_guidance_scale=7.,preference_guidance_scale=8.)
        prompt={k:torch.full((1,2,3),v) for k,v in (('uncond',-.2),('text',.1),('preference',.4))}
        context=torch.ones(1,2,4,4)*.03
        initial=torch.stack([torch.randn((2,4,4),generator=torch.Generator().manual_seed(s)) for s in (42,43,44)])
        scheduler=FlowMatchEulerDiscreteScheduler()
        scheduler.set_timesteps(28)
        live=initial.clone()
        batched={}
        for idx,timestep in enumerate(scheduler.timesteps):
            v=batched_velocity(pipe,live,timestep,prompt,context,args)
            if idx==0:
                expected=live*.125+timestep*.00001-.2*.25+8*.3*.25+7*.1*.03*.125+8*.3*.25
                torch.testing.assert_close(v,expected,rtol=1e-6,atol=1e-6)
            live=scheduler.step(v,timestep,live,return_dict=False)[0]
            if idx+1 in (7,14,21,28):
                batched[idx+1]=live.clone()
        for slot in range(3):
            scheduler=FlowMatchEulerDiscreteScheduler()
            scheduler.set_timesteps(28)
            live=initial[slot:slot+1].clone()
            for idx,timestep in enumerate(scheduler.timesteps):
                v=batched_velocity(pipe,live,timestep,prompt,context,args)
                live=scheduler.step(v,timestep,live,return_dict=False)[0]
                if idx+1 in batched:
                    torch.testing.assert_close(live,batched[idx+1][slot:slot+1],rtol=0,atol=0)

    def test_one_based_seed_tier_boundaries(self):
        self.assertEqual(required_steps('bon',15),(28,))
        self.assertEqual(required_steps('psp',15),tuple(range(1,29)))
        self.assertEqual(required_steps('psp',16),(7,14,21,28))
        self.assertEqual(required_steps('psp',23),(7,14,21,28))
        self.assertEqual(required_steps('psp',24),(7,14,28))
        self.assertEqual(required_steps('psp',31),(7,14,28))
        self.assertEqual(sum(len(required_steps(m,s)) for m,n in (('bon',16),('psp',32)) for s in range(n)),520)
        self.assertEqual(seeds(2206,2,'psp',[0,31]),[24062026,24062057])

    def test_export_exact_sparse_cells_and_reject_missing_terminal(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            protocol=dict(model='dualfashion',actual_steps=28,evaluation_policy=POLICY,source_sha256={},
                task_count=1,groups=[0],methods=['bon','psp'],slots={'bon':[0],'psp':[16,24]},world_size=1,
                policy_replay_nodes={'psp':[7,14,28],'dsp':[7,21,28]})
            db=sqlite3.connect(root/'metrics_rank0.sqlite')
            db.execute('CREATE TABLE protocol (json TEXT)')
            db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol),))
            db.execute('CREATE TABLE completed(method,group_id,task_index,seed,metric_rows)')
            db.execute('CREATE TABLE scores(method,group_id,task_index,uid,oid,candidate_index,seed,step,cs,cis,lpips,compatibility,personal)')
            for method,slots in protocol['slots'].items():
                for slot,seed in zip(slots,seeds(0,0,method,slots)):
                    steps=required_steps(method,slot)
                    db.execute('INSERT INTO completed VALUES (?,?,?,?,?)',(method,0,0,seed,len(steps)))
                    for step in steps:
                        db.execute('INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (method,0,0,10,20,slot,seed,step,1. if step==28 else None,2. if step==28 else None,
                             .5 if step==28 else None,.8,25.))
            db.commit()
            report=export(root,True)
            self.assertTrue(report['complete'])
            self.assertEqual(report['metric_rows'],8)
            with (root/'candidate_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.DictReader(f))
            tail={int(r['candidate_index']):r for r in rows if r['method']=='psp'}
            self.assertEqual(tail[16]['personal_s21'],'25.0')
            self.assertEqual(tail[24]['personal_s21'],'')
            self.assertEqual(tail[24]['personal'],'25.0')
            db.execute("DELETE FROM scores WHERE method='psp' AND candidate_index=24 AND step=28")
            db.commit()
            with self.assertRaisesRegex(ValueError,'Incomplete candidate'):
                export(root,True)
            db.close()


if __name__=='__main__':
    unittest.main()
