"""Supplementary BoN seed counts, with separately labelled OOM mitigations.

Imports the immutable original runner. Its old policies and result contracts
remain unchanged outside this process. Optional U-Net microbatching retains all
candidate states and computes mutual outfit guidance before splitting U-Net
inputs. Numerical equivalence across different FP16 batch layouts is audited,
not assumed.
"""
import hashlib
import json
import math
import os
from pathlib import Path

from fashion_psp.benchmarks import benchmark_difashion_online_efficiency as original

OLD_POLICY=original.policy
OLD_PREPARE=original.prepare
OLD_ENGINE=original.Engine


def policy(method,multiplier):
    if method=='bon' and multiplier in (3,6,12,24):
        return multiplier,((50,1),)
    return OLD_POLICY(method,multiplier)


def prepare(args):
    result=OLD_PREPARE(args)
    contract=result[-1]
    limit=int(os.environ.get('DIFASHION_TASK_LIMIT','0'))
    if limit:
        if not 0<limit<=len(result[0]):
            raise ValueError('Invalid smoke task limit')
        result=list(result)
        result[0]=result[0][:limit]
        contract['sampled_task_indices']=contract['task_indices']
        contract['task_indices']=contract['task_indices'][:limit]
        contract['tasks']=contract['tasks'][:limit]
    contract['task_limit']=limit
    cap=int(os.environ.get('DIFASHION_UNET_MICROBATCH','0'))
    if cap<0:
        raise ValueError('Negative U-Net microbatch')
    contract.update(experiment='supplementary_bon_3_6_12_24_and_separate_oom_mitigation_v1',
        allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'),unet_microbatch=cap,
        batch_semantics='all live seeds retained; U-Net forward chunks only' if cap else 'original simultaneous batch',
        verify_microbatch=os.environ.get('DIFASHION_VERIFY_MICROBATCH','0')=='1')
    if cap:
        contract['actual_unet_launches']=None
        contract['actual_denoising_steps']=50
        contract['generation']='FP16, no TF32; all live states retained; U-Net forward microbatch='+str(cap)
        contract['unet_launch_count']='measurement unet_launches counts physical forwards; logical_unet_calls counts diffusion-step calls'
    path=Path(__file__)
    contract['sources'][str(path.relative_to(original.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def forward_chunks(forward,sample,timestep,encoder_hidden_states,cap):
    import torch
    if cap<1:
        raise ValueError('Microbatch must be positive')
    return torch.cat([forward(sample[start:start+cap],timestep,
        encoder_hidden_states=encoder_hidden_states[start:start+cap],return_dict=False)[0]
        for start in range(0,len(sample),cap)],dim=0)


class Engine(OLD_ENGINE):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cap=int(os.environ.get('DIFASHION_UNET_MICROBATCH','0'))
        self.physical_forwards=0
        self.verify=os.environ.get('DIFASHION_VERIFY_MICROBATCH','0')=='1'
        self.verified=False
        if not self.cap:
            return
        forward=self.model.unet.forward
        def counted(sample,timestep,encoder_hidden_states,return_dict=False):
            self.physical_forwards+=1
            return forward(sample,timestep,encoder_hidden_states=encoder_hidden_states,return_dict=return_dict)
        def chunked(sample,timestep,encoder_hidden_states,return_dict=False):
            import torch
            if return_dict:
                raise ValueError('This runner requires tuple U-Net outputs')
            actual=forward_chunks(counted,sample,timestep,encoder_hidden_states,self.cap)
            if self.verify and not self.verified and len(sample)>self.cap:
                # The separate audit smoke begins with PFITB, whose full batch fits.
                reference=forward(sample,timestep,encoder_hidden_states=encoder_hidden_states,return_dict=False)[0]
                cosine=float(torch.nn.functional.cosine_similarity(actual.float().flatten(),reference.float().flatten(),dim=0))
                relative=float((actual.float()-reference.float()).norm()/reference.float().norm())
                if not math.isfinite(relative) or cosine<.9999 or relative>.01:
                    raise ValueError('U-Net microbatch numerical audit failed: '+str((cosine,relative)))
                report=dict(first_forward_cosine=cosine,first_forward_relative_l2=relative,
                    max_abs_difference=float((actual.float()-reference.float()).abs().max()),
                    input_batch=len(sample),microbatch=self.cap,
                    note='Single U-Net forward audit; no claim of identical full FP16 trajectories.')
                original.atomic_json(self.args.output_root/'microbatch_verification.json',report)
                print(json.dumps(report),flush=True)
                self.verified=True
            return (actual,)
        self.model.unet.forward=chunked

    def run(self,*args,**kwargs):
        self.physical_forwards=0
        result=super().run(*args,**kwargs)
        if self.cap:
            result['logical_unet_calls']=result['unet_launches']
            result['unet_launches']=self.physical_forwards
        result.update(unet_microbatch=self.cap,
            allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'))
        return result


def main():
    original.policy=policy
    original.prepare=prepare
    original.Engine=Engine
    original.main()


if __name__=='__main__':
    main()
