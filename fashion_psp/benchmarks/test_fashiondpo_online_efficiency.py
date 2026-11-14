"""Budget, adapter and DDIM survivor-continuation checks."""
import unittest
from pathlib import Path

from fashion_psp.benchmarks.benchmark_fashiondpo_online_efficiency import configurations, default_steps, particle_steps, policy


class ProtocolTests(unittest.TestCase):
    def test_defaults_and_budgets(self):
        root=Path(__file__).resolve().parents[2]
        for name in ('sample.py','inf4eval.py'):
            self.assertEqual(default_steps(root/'FashionDPO-main/fashiondpo'/name),50)
        self.assertEqual(len(configurations()),16)
        for method,n in configurations():
            self.assertEqual(particle_steps(*policy(method,n)),50*n)
        for n in (2,4,8,16):
            self.assertEqual(policy('dsp',n)[0],3*n//2)
        indices=list(range(12))
        self.assertEqual(sorted(i for rank in range(4) for i in indices[rank::4]),indices)

    def test_active_lora_is_unmerged(self):
        import torch
        from fashion_psp.benchmarks.fashiondpo_ddim import ActiveLoRALinear
        torch.manual_seed(7)
        base=torch.nn.Linear(9,8)
        down,up=torch.randn(4,9),torch.randn(8,4)
        layer=ActiveLoRALinear(base,down,up)
        x=torch.randn(3,5,9)
        expected=torch.nn.functional.linear(x,base.weight,base.bias)+torch.nn.functional.linear(torch.nn.functional.linear(x,down),up)
        self.assertTrue(torch.equal(layer(x),expected))
        self.assertGreater(float((layer(x)-base(x)).abs().max().detach()),0.)

    def test_scalar_category_history(self):
        import torch
        from fashion_psp.benchmarks.fashiondpo_ddim import CategoryHistory
        history=CategoryHistory({7:'value'})
        self.assertIn(torch.tensor(7),history)
        self.assertEqual(history[torch.tensor(7)],'value')
        self.assertNotIn(torch.tensor(8),history)

    def test_ddim_survivor_continuation(self):
        import torch
        from diffusers import DDIMScheduler
        for method in ('psp','dsp'):
            initial,nodes=policy(method,4)
            torch.manual_seed(42)
            start=torch.randn(initial,4,4,4,4)
            def run(prune):
                scheduler=DDIMScheduler(num_train_timesteps=1000,clip_sample=False)
                scheduler.set_timesteps(50)
                value=start.clone();seeds=list(range(initial));batches=[]
                for step,t in enumerate(scheduler.timesteps,start=1):
                    batches.append(len(seeds))
                    # Context couples four slots of the same outfit, never seeds.
                    velocity=.05*torch.tanh(value)+.02*value.mean(dim=1,keepdim=True)
                    value=scheduler.step(velocity.reshape(-1,4,4,4),t,value.reshape(-1,4,4,4),eta=0.).prev_sample.reshape(len(seeds),4,4,4,4)
                    if prune and step in dict(nodes):
                        keep=dict(nodes)[step]
                        # Keep the largest seed IDs, exercising whole-outfit rows.
                        ids=sorted(range(len(seeds)),key=lambda i:seeds[i])[-keep:]
                        value=value[ids];seeds=[seeds[i] for i in ids]
                return value,seeds,batches
            whole,_,_=run(False);survivor,seeds,batches=run(True)
            self.assertTrue(torch.allclose(survivor,whole[seeds],rtol=1e-5,atol=1e-5))
            self.assertEqual(sum(batches),4*50)


if __name__=='__main__':unittest.main()
