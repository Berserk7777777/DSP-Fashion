"""Default-50 DDIM FashionDPO online BoN/PSP/DSP runtime and memory benchmark."""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[2]


def policy(method, multiplier):
    if method=='bon' and multiplier in (2,3,4,6,8,12,16,24):
        return multiplier, ((50,1),)
    if multiplier not in (2,4,8,16):
        raise ValueError('Invalid multiplier')
    if method=='psp':
        return 2*multiplier, ((13,multiplier),(24,multiplier//2),(50,1))
    if method=='dsp':
        return 3*multiplier//2, ((13,multiplier),(37,multiplier//2),(50,1))
    raise ValueError('Invalid method')


def configurations():
    return [(m,n) for n in (2,4,8,16) for m in ('bon','psp','dsp')]+[('bon',n) for n in (3,6,12,24)]


def particle_steps(initial,nodes):
    previous=total=0
    for step,keep in nodes:
        total+=(step-previous)*initial
        previous,initial=step,keep
    return total


def default_steps(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node,ast.Call) and any(isinstance(a,ast.Constant) and a.value=='--num_inference_steps' for a in node.args):
            return next(ast.literal_eval(k.value) for k in node.keywords if k.arg=='default')
    raise ValueError('Default step argument not found')


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');os.replace(temp,path)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data-root','image-root','model-path','base-model','personal-clip-weights','output-root'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--rank',type=int,default=int(os.environ.get('SLURM_PROCID','0')))
    p.add_argument('--world-size',type=int,default=4)
    p.add_argument('--tasks',type=int,default=12)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--sample-seed',type=int,default=20261112)
    p.add_argument('--seed-base',type=int,default=2026)
    p.add_argument('--unet-microbatch',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--retry-failures-from',type=Path)
    args=p.parse_args()
    if not 0<=args.rank<args.world_size or min(args.tasks,args.repeats)<1 or args.unet_microbatch<0:
        p.error('Invalid rank/tasks/repeats/microbatch')
    return args


def prepare(args):
    import numpy as np
    from diffusers import DDIMScheduler
    from collect_ifashion_fitb_candidates import task_rows
    for name in ('sample.py','inf4eval.py'):
        if default_steps(ROOT/'FashionDPO-main/fashiondpo'/name)!=50:
            raise ValueError('Upstream default changed')
    scheduler=DDIMScheduler.from_pretrained(str(args.base_model),subfolder='scheduler')
    scheduler.set_timesteps(50)
    if len(scheduler.timesteps)!=50:
        raise ValueError('Expected default-50 DDIM calls')
    data=args.data_root/'ifashion'
    tasks=task_rows(np.load(data/'processed/new_fitb_test.npy',allow_pickle=True).item())
    indices=sorted(random.Random(args.sample_seed).sample(range(len(tasks)),args.tasks))
    assigned=[tasks[i] for i in indices[args.rank::args.world_size]]
    configs=configurations()
    if args.smoke:
        assigned=[tasks[indices[args.rank]]]
        configs=[('bon',2),('psp',2),('dsp',2)]
    history=np.load(data/'processed/test_hist_latents.npy',allow_pickle=True).item()
    personal=np.load(data/'processed/test_history_clipembs.npy',allow_pickle=True).item()
    for i in indices:
        task=tasks[i]
        if len(task['outfit'])!=4 or list(task['outfit']).count(0)!=1:
            raise ValueError('Invalid FITB task')
        user=personal.get(task['uid'],personal.get(str(task['uid']),{}))
        for category in task['category']:
            value=user.get(int(category),user.get(str(int(category))))
            if value is None or not np.isfinite(value).all() or not np.linalg.norm(value):
                raise ValueError('Missing Personal target')
    manifest=json.loads((args.model_path/'download_manifest.json').read_text())
    if manifest['status']!='complete' or manifest['revision']!='43381cca9cbe2013ffd9081e92b92c7b0a318df3':
        raise ValueError('Unexpected FashionDPO weights')
    root_encoder=args.model_path/'diffusion_pytorch_model.bin'
    encoder_sha=hashlib.sha256(root_encoder.read_bytes()).hexdigest()
    if encoder_sha!='91d1d7eec0dcde9c604707d1610fd2acbf9819bbed101cba5ed9c207dc4a45df':
        raise ValueError('Encoder hash changed')
    # The released root file is exactly the original iFashion non-EMA encoder.
    inherited_encoder=Path('/project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000/checkpoint-15000/fashion_encoder/diffusion_pytorch_model.bin')
    if not inherited_encoder.is_file() or hashlib.sha256(inherited_encoder.read_bytes()).hexdigest()!=encoder_sha:
        raise ValueError('Unverified missing iFashion encoder fallback')
    retry=None
    if args.retry_failures_from:
        rows=[json.loads(s) for s in (args.retry_failures_from/('measurements_rank%d.jsonl'%args.rank)).read_text().splitlines() if s]
        retry={(r['task_type'],r['method'],r['multiplier']) for r in rows if r['status']!='ok'}
    sources=[Path(__file__),ROOT/'fashion_psp/benchmarks/fashiondpo_ddim.py',
        ROOT/'DiFashion-main/DiFashion/models/difashion.py',ROOT/'DiFashion-main/tools/collect_ifashion_fitb_candidates.py',
        ROOT/'fashion_psp/benchmarks/benchmark_difashion_online_efficiency.py',ROOT/'FashionDPO-main/fashiondpo/sample.py',
        ROOT/'FashionDPO-main/fashiondpo/inf4eval.py']
    contract=dict(schema=1,backbone='FashionDPO',actual_steps=50,default_steps=50,scheduler='DDIMScheduler',ddim_eta=0.,
        model_revision=manifest['revision'],encoder_sha256=encoder_sha,
        inherited_model='Official FashionDPO omits models/difashion.py; use inherited DiFashion architecture, audited against uninterrupted DDIM',
        encoder_provenance='Released root file exactly matches original iFashion non-EMA fashion_encoder by SHA256',
        lora='All 256 original tensors in 128 active unmerged rank-4 projections; scale=1; SDPA attention',
        task_indices=indices,assigned_tasks=[t['task_index'] for t in assigned],assigned_configs=configs,
        rank=args.rank,world_size=args.world_size,repeats=args.repeats,sample_seed=args.sample_seed,seed_base=args.seed_base,smoke=args.smoke,
        policies={m+'_'+str(n):dict(initial_seeds=policy(m,n)[0],nodes=policy(m,n)[1],particle_steps=particle_steps(*policy(m,n))) for m,n in configurations()},
        generation='FP16 autocast; FP32 parameter storage; no TF32; batched live candidates; no CPU offload',
        reward='Direct FP32 OpenCLIP Personal; GOR mean over four generated items',
        history_lookup='Scalar tensor category keys normalized to int; same intended history in online and inherited reference paths',
        seed_mapping='base + task_index*10000 + slot; nested across methods and repeats',
        guidance=dict(category=12.,history=4.,mutual=5.,mutual_mix_eta=.1),
        gor='Four jointly generated outfit slots, zero item IDs and empty-image context; no GT images or GT IDs',
        terminal_image='post-DDIM latent; intermediate inherited guided-epsilon x0 clamped [-1,1]',
        timing='CUDA-synchronized end-to-end online inputs, encode, generation, reached decode/reward/pruning; excludes model load, warmup, serialization',
        memory='Peak allocated/reserved including generator, text encoder, active LoRA, FP32 reward; GiB=2^30 bytes',
        unet_microbatch=args.unet_microbatch,allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'),
        retry_failures_from=str(args.retry_failures_from) if retry is not None else None,retry_configurations=sorted(retry) if retry is not None else None,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        assets=[dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in
            [args.model_path/'checkpoint_ifashion/unet/diffusion_pytorch_model.bin',args.model_path/'checkpoint_ifashion/attn/pytorch_lora_weights.bin',root_encoder,args.personal_clip_weights]],
        generated_images_saved=0,saved_latents=0,allocation_release_requested=False)
    return assigned,history,personal,configs,retry,contract


def main():
    sys.path.insert(0,str(ROOT/'DiFashion-main/tools'))
    sys.path.insert(0,str(ROOT/'DualFashion-main'))
    import torch
    import numpy as np
    from fashion_psp.benchmarks.fashiondpo_ddim import Engine
    args=parse_args()
    tasks,history,personal,configs,retry,contract=prepare(args)
    if args.preflight_only:
        print(json.dumps(contract,indent=2),flush=True);return
    args.output_root.mkdir(parents=True,exist_ok=True)
    config=args.output_root/('config_rank%d.json'%args.rank)
    if config.exists() and json.loads(config.read_text())!=json.loads(json.dumps(contract)):
        raise ValueError('Contract changed; use a separate output root')
    atomic_json(config,contract)
    torch.set_num_threads(8);torch.manual_seed(2026);np.random.seed(2026)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    engine=Engine(args,history,personal)
    path=args.output_root/('measurements_rank%d.jsonl'%args.rank)
    rows=[json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []
    done={(r['task_type'],r['task_index'],r['method'],r['multiplier'],r['repeat']) for r in rows}
    warmed,failed=set(),set()
    def measure(task,kind,method,n,repeat,warmup):
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        row=dict(task_type=kind,task_index=task['task_index'],uid=task['uid'],oid=task['oid'],method=method,multiplier=n,
            repeat=repeat,rank=args.rank,warmup=warmup,device=torch.cuda.get_device_name(),job_id=os.environ.get('SLURM_JOB_ID'),
            gpu_binding=os.environ.get('CUDA_VISIBLE_DEVICES'),precision='FP16 autocast / FP32 Personal / active LoRA',
            allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'),unet_microbatch=args.unet_microbatch)
        try:
            with torch.inference_mode():
                result=engine.run(task,kind,method,n,audit=args.smoke and warmup and method=='bon')
            row.update(status='ok',**result)
        except torch.cuda.OutOfMemoryError as exc:
            row.update(status='oom',error=str(exc),runtime_s=None,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            failed.add((kind,method,n));engine.events=[];gc.collect();torch.cuda.empty_cache()
        return row
    for kind in ('pfitb','gor'):
        for task in tasks:
            for repeat in range(args.repeats):
                order=list(configs);random.Random(args.sample_seed+task['task_index']*100+repeat).shuffle(order)
                # Native uninterrupted audit precedes all smoke measurements.
                if args.smoke:order.sort(key=lambda v:v[0]!='bon')
                for method,n in order:
                    key=(kind,task['task_index'],method,n,repeat);ck=(kind,method,n)
                    if key in done or retry is not None and ck not in retry:continue
                    if ck not in warmed:
                        warm=measure(tasks[0],kind,method,n,-1,True)
                        with (args.output_root/('warmup_rank%d.jsonl'%args.rank)).open('a') as f:f.write(json.dumps(warm)+'\n')
                        print(json.dumps({k:v for k,v in warm.items() if k not in ('trace','active_item_batch_by_step')}),flush=True)
                        warmed.add(ck)
                    if ck in failed:
                        row=dict(task_type=kind,task_index=task['task_index'],method=method,multiplier=n,repeat=repeat,rank=args.rank,status='skipped_after_config_oom',warmup=False)
                    else:row=measure(task,kind,method,n,repeat,False)
                    with path.open('a') as f:
                        f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                    done.add(key);rows.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k not in ('trace','active_item_batch_by_step')}),flush=True)
    atomic_json(args.output_root/('complete_rank%d.json'%args.rank),dict(complete=True,measurement_records=len(rows),
        successful=sum(r['status']=='ok' for r in rows),oom_configurations=sorted(failed),allocation_release_requested=False))


if __name__=='__main__':main()
