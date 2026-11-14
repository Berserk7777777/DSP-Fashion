import unittest
from fashion_psp.benchmarks.benchmark_difashion_extra_bon import policy,forward_chunks
from fashion_psp.benchmarks.benchmark_difashion_online_efficiency import particle_steps


class ExtraBonTests(unittest.TestCase):
    def test_task_shards_cover_each_task_and_multiplier_once(self):
        from fashion_psp.benchmarks.benchmark_difashion_extra_bon_sharded import partition
        pairs=[]
        for rank in range(4):
            tasks,multipliers=partition(list(range(12)),[3,6,12,24],rank,4)
            assigned=[m for i,m in enumerate(multipliers) if i%4==rank]
            self.assertEqual(len(tasks),3)
            self.assertEqual(assigned,[3,6,12,24])
            pairs.extend((t,m) for t in tasks for m in assigned)
        self.assertEqual(len(pairs),48)
        self.assertEqual(len(set(pairs)),48)

    def test_seed_counts_and_original_search_budgets(self):
        for count in (3,6,12,24):
            initial,nodes=policy('bon',count)
            self.assertEqual(initial,count)
            self.assertEqual(nodes,((50,1),))
            self.assertEqual(particle_steps(initial,nodes),50*count)
        for count in (2,4,8,16):
            for method in ('bon','psp','dsp'):
                initial,nodes=policy(method,count)
                self.assertEqual(particle_steps(initial,nodes),50*count)
        with self.assertRaises(ValueError):
            policy('psp',3)

    def test_microbatch_keeps_input_condition_alignment(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Run tensor alignment check in the server Torch environment')
        calls=[]
        def forward(sample,timestep,encoder_hidden_states,return_dict):
            calls.append(len(sample))
            return (sample*2+encoder_hidden_states+float(timestep),)
        sample=torch.arange(11,dtype=torch.float32).reshape(-1,1)
        conditions=torch.arange(100,111,dtype=torch.float32).reshape(-1,1)
        actual=forward_chunks(forward,sample,2,conditions,4)
        self.assertEqual(calls,[4,4,3])
        torch.testing.assert_close(actual,sample*2+conditions+2,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
