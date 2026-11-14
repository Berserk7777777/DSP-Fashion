"""Check exact budgets and PNDM pruning using the actual DiFashion loop."""
import unittest
import torch
from fashion_psp.benchmarks.benchmark_difashion_online_efficiency import policy, particle_steps, select_state
from fashion_psp.experiments.test_difashion_segmented_psp import toy_model, DiFashion


class EfficiencyTests(unittest.TestCase):
    def test_all_methods_have_equal_strict50_particle_budget(self):
        for multiplier in (2,4,8,16):
            for method in ('bon','psp','dsp'):
                initial,nodes=policy(method,multiplier)
                self.assertEqual(particle_steps(initial,nodes),50*multiplier)
                self.assertTrue(all(1<=keep<=initial for _,keep in nodes))
        self.assertEqual(policy('dsp',4),(6,((13,4),(37,2),(50,1))))

    def test_batched_pruned_pndm_matches_uninterrupted_seeds_for_both_tasks(self):
        for items in (1,4):
            def run(model,n,state=None,stop=50,initial=None):
                outfit=torch.tensor([[0,2,3,4]]*n) if items==1 else torch.zeros(n,4,dtype=torch.long)
                return DiFashion.fashion_generation(model,
                    uids=torch.full((n,),9),oids=torch.full((n,),17),
                    input_ids=torch.arange(12).reshape(1,4,3).repeat(n,1,1),
                    olists=outfit,category=torch.tensor([[1,2,3,4]]*n),history={9:{}},
                    outfit_latents=torch.arange(64).reshape(4,4,2,2).float().repeat(n,1,1,1)/100,
                    null_latent=torch.zeros(4,2,2),category_guidance_scale=12.,hist_guidance_scale=4.,mutual_guidance_scale=5.,
                    init_latents=initial,sampling_state=state,num_inference_steps=49,
                    output_type='sampling_state',stop_after_step=stop)
            initial=torch.randn((3*items,4,2,2),generator=torch.Generator().manual_seed(2026))
            reference=run(toy_model(),3,initial=initial)
            model=toy_model()
            state=run(model,3,initial=initial,stop=13)
            state=select_state(state,[2,0],items)
            state=run(model,2,state=state,stop=37)
            state=select_state(state,[0],items)
            state=run(model,1,state=state)
            torch.testing.assert_close(state['latents'],reference['latents'][2*items:3*items],rtol=0,atol=0)
            self.assertEqual(model.unet.calls,50)
            self.assertEqual(state['scheduler_state']['counter'],50)


if __name__=='__main__':
    unittest.main()
