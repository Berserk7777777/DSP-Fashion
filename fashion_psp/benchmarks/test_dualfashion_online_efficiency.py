"""Check equal budgets, survivor continuation, and native terminal semantics."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from fashion_psp.benchmarks.dualfashion_efficiency_policy import configurations, particle_steps, policy, task_shard


class ProtocolTests(unittest.TestCase):
    def test_budgets_and_corresponding_bon_pools(self):
        for multiplier in (2,4,8,16):
            for method in ('bon','psp','dsp'):
                self.assertEqual(particle_steps(*policy(method,multiplier)),28*multiplier)
            self.assertEqual(policy('dsp',multiplier)[0],multiplier*3//2)
        self.assertEqual([policy('dsp',m)[0] for m in (2,4,8,16)],[3,6,12,24])
        self.assertEqual(len(configurations()),16)
        self.assertEqual(len(set(configurations())),16)

    def test_shards_cover_every_task_once(self):
        indices = [474,720,841,849,863,997,1023,1450,1566,1783,1942,2069]
        shards = [task_shard(indices,r) for r in range(4)]
        self.assertEqual([len(x) for x in shards],[3]*4)
        self.assertEqual(sorted(t for s in shards for t in s),indices)

    def test_live_pruning_continues_latents_and_scores_post_euler_terminal(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch required for tensor continuation test')
        from fashion_psp.benchmarks.benchmark_dualfashion_online_efficiency import Engine
        class Scheduler:
            def set_timesteps(self,n,device):
                self.timesteps = list(range(n))
            def step(self,velocity,timestep,latents,return_dict=False):
                assert self._step_index == timestep
                return (latents-velocity/28,)
        batches, scored = [], []
        def velocity(pipe,latents,*unused):
            batches.append(len(latents))
            return torch.ones_like(latents)*.125
        class Event:
            def __init__(self,**unused): pass
            def record(self): pass
            def elapsed_time(self,other): return 1.
        engine = Engine.__new__(Engine)
        engine.args = SimpleNamespace(seed_base=2026)
        engine.device = torch.device('cpu')
        engine.infer = SimpleNamespace()
        engine.pipe = SimpleNamespace(scheduler=Scheduler(),transformer=None)
        engine.native = SimpleNamespace(
            latents_from_seeds=lambda p,seeds,shape,d:torch.tensor(seeds,dtype=torch.float64).reshape(-1,1,1,1),
            compute_stage2_context_offset=lambda *unused:None,
            batched_velocity=velocity,
            estimate_x0_from_flowmatch=lambda s,v,x,i:x+1000)
        def score(uid,category,latents):
            scored.append(latents.clone())
            return latents.flatten().tolist(),0.,0.
        engine.score = score
        with patch('torch.cuda.synchronize'),patch('torch.cuda.Event',Event):
            final,result = engine.search(0,0,9,1,torch.zeros(1,3,1,1,1),{},'psp',4)
        self.assertEqual(batches,[8]*7+[4]*7+[2]*14)
        self.assertEqual(len(result['trace']),3)
        self.assertAlmostEqual(float(final.flatten()[0]),2026+7-.125,places=8)
        self.assertAlmostEqual(float(scored[-1].max()),2026+7-.125,places=8)
        self.assertGreater(float(scored[0].min()),3000)


if __name__ == '__main__':
    unittest.main()
