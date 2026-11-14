"""Batched, online BoN/PSP/DSP timing on strict-50 DiFashion PFITB and GOR.

No candidate cache, generated image, or continuation latent is written. Each
rank owns one compute multiplier and one GPU; all methods share its task sample.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def policy(method, multiplier):
    if multiplier not in (2, 4, 8, 16):
        raise ValueError('Expected multiplier 2, 4, 8, or 16')
    if method == 'bon':
        return multiplier, ((50, 1),)
    if method == 'psp':
        return multiplier * 2, ((13, multiplier), (24, multiplier // 2), (50, 1))
    if method == 'dsp':
        return multiplier * 3 // 2, ((13, multiplier), (37, multiplier // 2), (50, 1))
    raise ValueError(method)


def particle_steps(initial, nodes):
    previous, total, active = 0, 0, initial
    for step, keep in nodes:
        total += (step - previous) * active
        previous, active = step, keep
    return total


def select_state(state, indices, items):
    """Reindex every PNDM history tensor by whole surviving outfit blocks."""
    import torch
    size = state['latents'].shape[0]
    flat = torch.tensor([i * items + j for i in indices for j in range(items)],
                        device=state['latents'].device, dtype=torch.long)
    def choose(value):
        if torch.is_tensor(value) and value.ndim and value.shape[0] == size:
            return value.index_select(0, flat)
        if isinstance(value, list):
            return [choose(v) for v in value]
        if isinstance(value, dict):
            return {k: choose(v) for k, v in value.items()}
        return value
    # timesteps is a Python list of scalar integers, not a particle dimension.
    return {k: choose(v) if k != 'timesteps' else v for k, v in state.items()}


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'image-root', 'checkpoint-root', 'base-model', 'personal-clip-weights', 'output-root'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--rank', type=int, default=int(os.environ.get('SLURM_PROCID', '0')))
    p.add_argument('--world-size', type=int, default=4)
    p.add_argument('--tasks', type=int, default=12)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--sample-seed', type=int, default=20261112)
    p.add_argument('--seed-base', type=int, default=2026)
    p.add_argument('--multipliers', default='2,4,8,16')
    p.add_argument('--methods', default='bon,psp,dsp')
    p.add_argument('--task-types', default='pfitb,gor')
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size or args.tasks < 1 or args.repeats < 1:
        p.error('Invalid rank/tasks/repeats')
    return args


def prepare(args):
    import numpy as np
    from diffusers import PNDMScheduler
    from collect_ifashion_fitb_candidates import task_rows
    data_root = args.data_root / 'ifashion'
    raw = np.load(data_root / 'processed/new_fitb_test.npy', allow_pickle=True).item()
    all_tasks = task_rows(raw)
    if args.tasks > len(all_tasks):
        raise ValueError('Requested sample exceeds available tasks')
    indices = sorted(random.Random(args.sample_seed).sample(range(len(all_tasks)), args.tasks))
    tasks = [all_tasks[i] for i in indices]
    scheduler = PNDMScheduler.from_pretrained(str(args.base_model), subfolder='scheduler')
    scheduler.set_timesteps(49)
    if len(scheduler.timesteps) != 50:
        raise ValueError('Strict 50-call scheduler contract failed')
    history = np.load(data_root / 'processed/test_hist_latents.npy', allow_pickle=True).item()
    personal = np.load(data_root / 'processed/test_history_clipembs.npy', allow_pickle=True).item()
    for task in tasks:
        for category in task['category']:
            user = personal.get(task['uid'], personal.get(str(task['uid']), {}))
            value = user.get(int(category), user.get(str(int(category))))
            if value is None or not np.isfinite(value).all() or np.linalg.norm(value) == 0:
                raise ValueError('Missing/invalid Personal history for sampled task/category')
    multipliers = [int(x) for x in args.multipliers.split(',')]
    methods = args.methods.split(',')
    task_types = args.task_types.split(',')
    if set(task_types) - {'pfitb', 'gor'} or len(set(multipliers)) != len(multipliers):
        raise ValueError('Invalid task types or duplicate multipliers')
    policies = {}
    for multiplier in multipliers:
        for method in methods:
            initial, nodes = policy(method, multiplier)
            budget = particle_steps(initial, nodes)
            assert budget == multiplier * 50
            policies['%s_%s' % (method, multiplier)] = dict(initial_seeds=initial, nodes=nodes, particle_steps=budget)
    sources = [Path(__file__), ROOT/'DiFashion-main/DiFashion/models/difashion.py',
               ROOT/'DiFashion-main/tools/collect_ifashion_fitb_candidates.py']
    assets = [data_root/'processed/new_fitb_test.npy', data_root/'processed/test_hist_latents.npy',
              data_root/'processed/test_history_clipembs.npy', args.personal_clip_weights,
              args.checkpoint_root/'checkpoint-15000/unet_ema/diffusion_pytorch_model.bin',
              args.checkpoint_root/'checkpoint-15000/fashion_encoder_ema/diffusion_pytorch_model.bin',
              args.base_model/'scheduler/scheduler_config.json']
    contract = dict(schema=1, backbone='DiFashion', actual_unet_launches=50, scheduler_argument=49,
                    task_indices=indices, sample_seed=args.sample_seed, repeats=args.repeats,
                    tasks=[dict(task_index=t['task_index'], uid=t['uid'], oid=t['oid']) for t in tasks],
                    task_types=task_types, policies=policies, seed_base=args.seed_base,
                    seed_mapping='base + task_index*10000 + slot; same nested seeds for all methods/repeats',
                    reward='FP32 Personal; GOR mean of four item Personal scores',
                    generation='FP16 autocast; no TF32; one tensor batch of all currently live seeds',
                    decode_microbatch=4, reward_microbatch=16,
                    guidance=dict(category=12., history=4., mutual=5.),
                    gor='All four outfit slots generated jointly; no GT images or GT item IDs used',
                    timing='CUDA synchronized end-to-end online inference, input load/encode and all reached decode/reward/prune included; model load, warmup and output serialization excluded',
                    memory='CUDA peak allocated/reserved including resident generator and reward; no CPU offload',
                    warmup='one unrecorded inference for each method/task type/multiplier on first sampled task',
                    order='deterministic shuffled method order per task/repeat',
                    allocation_release_requested=False, generated_images_saved=0,
                    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    assets=[dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in assets])
    return tasks, history, personal, multipliers, methods, task_types, contract


class Engine:
    def __init__(self, args, history, personal):
        import numpy as np
        import torch
        from diffusers import UNet2DConditionModel
        from diffusers.training_utils import EMAModel
        from torchvision import transforms
        from collect_ifashion_fitb_candidates import DiFashion, MutualEncoder, data_utils, make_model_args
        sys.path.insert(0, str(ROOT/'DualFashion-main'))
        import open_clip
        from safetensors.torch import load_file
        self.args, self.history, self.personal = args, history, personal
        self.device = torch.device('cuda:0')
        ids = np.load(args.data_root/'ifashion/new_id_cate_dict.npy',allow_pickle=True).item()
        self.model = DiFashion(make_model_args(args),logging.getLogger('efficiency'),len(ids),self.device).to(self.device).eval()
        self.model.vae.enable_slicing()
        for name, cls, target in (('unet_ema',UNet2DConditionModel,self.model.unet),('fashion_encoder_ema',MutualEncoder,self.model.fashion_encoder)):
            ema=EMAModel.from_pretrained(str(args.checkpoint_root/'checkpoint-15000'/name),cls)
            ema.copy_to(target.parameters())
            del ema
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms('ViT-H-14',pretrained=None)
        self.clip.load_state_dict(load_file(str(args.personal_clip_weights),device='cpu'),strict=True)
        self.clip=self.clip.to(self.device).eval().requires_grad_(False)
        paths=np.load(args.data_root/'ifashion/new_all_item_image_paths.npy',allow_pickle=True)
        self.dataset=data_utils.ImagePathDataset(str(args.image_root),paths,transforms.Compose([
            transforms.Resize(512,interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(512),transforms.ToTensor()]),do_normalize=True)
        self.unet_events=[]
        self.forward_batches=[]
        def before(module, arguments):
            event=torch.cuda.Event(enable_timing=True)
            event.record()
            self.unet_events.append([event,None])
            self.forward_batches.append(int(arguments[0].shape[0])//4)
        def after(module, arguments, result):
            event=torch.cuda.Event(enable_timing=True)
            event.record()
            self.unet_events[-1][1]=event
        self.model.unet.register_forward_pre_hook(before)
        self.model.unet.register_forward_hook(after)

    def score(self, task, latents, task_type):
        import numpy as np
        import torch
        import torch.nn.functional as F
        images=[]
        slicing=self.model.vae.use_slicing
        self.model.vae.disable_slicing()
        torch.cuda.synchronize()
        began=time.perf_counter()
        try:
            with torch.autocast('cuda',dtype=torch.float16):
                for chunk in latents.split(4):
                    decoded=self.model.vae.decode(chunk/self.model.vae.config.scaling_factor,return_dict=False)[0]
                    images.extend(self.model.image_processor.postprocess(decoded,output_type='pil',do_denormalize=[True]*len(chunk)))
        finally:
            if slicing: self.model.vae.enable_slicing()
        torch.cuda.synchronize()
        decode_s=time.perf_counter()-began
        began=time.perf_counter()
        categories=task['category'] if task_type=='gor' else [task['category'][list(task['outfit']).index(0)]]
        user=self.personal.get(task['uid'],self.personal.get(str(task['uid']),{}))
        targets=F.normalize(torch.as_tensor(np.stack([np.asarray(user.get(int(c),user.get(str(int(c)))),dtype=np.float32).reshape(-1) for c in categories]),device=self.device),dim=-1)
        features=[]
        with torch.autocast('cuda',enabled=False):
            for start in range(0,len(images),16):
                pixels=torch.stack([self.preprocess(im.convert('RGB')) for im in images[start:start+16]]).to(self.device)
                features.append(F.normalize(self.clip.encode_image(pixels).float(),dim=-1))
            features=torch.cat(features).reshape(-1,len(categories),targets.shape[-1])
            scores=(100*(features*targets.unsqueeze(0)).sum(-1)).mean(-1).cpu().tolist()
        torch.cuda.synchronize()
        return scores,decode_s,time.perf_counter()-began

    def run(self, task, task_type, method, multiplier):
        import torch
        initial,nodes=policy(method,multiplier)
        items=4 if task_type=='gor' else 1
        self.unet_events=[]
        self.forward_batches=[]
        torch.cuda.synchronize()
        began=time.perf_counter()
        outfit=torch.zeros(4,dtype=torch.long,device=self.device) if task_type=='gor' else torch.as_tensor(task['outfit'],device=self.device)
        pixels=torch.stack([self.dataset[int(i)] for i in outfit]).to(self.device)
        with torch.autocast('cuda',dtype=torch.float16):
            outfit_latents=self.model.vae.encode(pixels).latent_dist.mode()*self.model.vae.config.scaling_factor
        null_latent=outfit_latents[0 if task_type=='gor' else list(task['outfit']).index(0)]
        alive=[self.args.seed_base+task['task_index']*10000+i for i in range(initial)]
        state=None
        trace=[]
        generation_s=decode_s=reward_s=prune_s=0.
        for step,keep in nodes:
            n=len(alive)
            # One RNG per outfit seed; GOR draws its four item latents together.
            # This preserves the same item initialization when the live batch shrinks.
            init=None
            if state is None:
                init=torch.cat([torch.randn((items,4,64,64),device=self.device,
                    generator=torch.Generator(device=self.device).manual_seed(seed),dtype=self.model.text_encoder.dtype)
                    for seed in alive])*self.model.noise_scheduler.init_noise_sigma
            torch.cuda.synchronize()
            started=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.float16):
                state=self.model.fashion_generation(
                    uids=torch.full((n,),task['uid'],device=self.device),oids=torch.full((n,),task['oid'],device=self.device),
                    input_ids=torch.as_tensor(task['input_ids'],device=self.device).unsqueeze(0).repeat(n,1,1),
                    olists=outfit.unsqueeze(0).repeat(n,1),category=torch.as_tensor(task['category'],device=self.device).unsqueeze(0).repeat(n,1),
                    history=self.history,num_inference_steps=49,category_guidance_scale=12.,hist_guidance_scale=4.,mutual_guidance_scale=5.,
                    outfit_latents=outfit_latents.repeat(n,1,1,1),null_latent=null_latent,init_latents=init,
                    sampling_state=state,stop_after_step=step,output_type='sampling_state')
            torch.cuda.synchronize()
            generation_s+=time.perf_counter()-started
            scores,decoded,scored=self.score(task,state['latents'] if step==50 else state['x_prediction'],task_type)
            if len(scores)!=n or not all(__import__('math').isfinite(x) for x in scores):
                raise ValueError('Nonfinite/incomplete online Personal scores')
            decode_s+=decoded
            reward_s+=scored
            started=time.perf_counter()
            indices=sorted(sorted(range(n),key=lambda i:(-scores[i],alive[i]))[:keep],key=lambda i:alive[i])
            trace.append(dict(step=step,seeds_before=list(alive),scores=scores,seeds_after=[alive[i] for i in indices]))
            if step!=50:
                state=select_state(state,indices,items)
            alive=[alive[i] for i in indices]
            torch.cuda.synchronize()
            prune_s+=time.perf_counter()-started
        torch.cuda.synchronize()
        runtime=time.perf_counter()-began
        budget=sum(self.forward_batches)
        if len(self.forward_batches)!=50 or budget!=multiplier*50*items:
            raise ValueError('Actual active batch/particle-step budget differs from planned budget')
        unet_s=sum(a.elapsed_time(b) for a,b in self.unet_events)/1000
        winner=trace[-1]['seeds_before'].index(alive[0])
        return dict(runtime_s=runtime,generation_s=generation_s,unet_cuda_s=unet_s,decode_s=decode_s,reward_s=reward_s,prune_s=prune_s,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                    initial_seeds=initial,particle_steps=particle_steps(initial,nodes),item_particle_steps=budget,
                    unet_launches=len(self.forward_batches),active_item_batch_by_step=self.forward_batches,
                    selected_seed=alive[0],selected_personal=trace[-1]['scores'][winner],trace=trace)


def main():
    sys.path.insert(0,str(ROOT/'DiFashion-main/tools'))
    sys.path.insert(0,str(ROOT))
    import torch
    import numpy as np
    args=parse_args()
    tasks,history,personal,multipliers,methods,task_types,contract=prepare(args)
    assigned=[x for i,x in enumerate(multipliers) if i%args.world_size==args.rank]
    if args.preflight_only:
        print(json.dumps(dict(contract=contract,assigned_multipliers=assigned),indent=2),flush=True)
        return
    args.output_root.mkdir(parents=True,exist_ok=True)
    config=args.output_root/('config_rank%d.json'%args.rank)
    if config.exists() and json.loads(config.read_text())!=json.loads(json.dumps(contract)):
        raise ValueError('Benchmark contract changed; use a separate output directory')
    atomic_json(config,contract)
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    engine=Engine(args,history,personal)
    path=args.output_root/('measurements_rank%d.jsonl'%args.rank)
    rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done={(r['task_type'],r['task_index'],r['method'],r['multiplier'],r['repeat']) for r in rows}
    warmed=set()
    failed=set()
    def measure(task,task_type,method,multiplier,repeat,warmup):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row=dict(task_type=task_type,task_index=task['task_index'],uid=task['uid'],oid=task['oid'],
                 method=method,multiplier=multiplier,repeat=repeat,rank=args.rank,device=torch.cuda.get_device_name(),warmup=warmup,
                 job_id=os.environ.get('SLURM_JOB_ID'),gpu_binding=os.environ.get('CUDA_VISIBLE_DEVICES'))
        try:
            with torch.inference_mode(): result=engine.run(task,task_type,method,multiplier)
            row.update(status='ok',**result)
        except torch.cuda.OutOfMemoryError as exc:
            row.update(status='oom',error=str(exc),runtime_s=None,
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            # Do not fabricate timings, reduce the seed pool or switch to serial generation.
            failed.add((task_type,method,multiplier))
            engine.unet_events=[]
            gc.collect()
            torch.cuda.empty_cache()
        return row
    for multiplier in assigned:
        for task_type in task_types:
            for task in tasks:
                for repeat in range(args.repeats):
                    order=list(methods)
                    random.Random(args.sample_seed+task['task_index']*100+repeat).shuffle(order)
                    for method in order:
                        key=(task_type,task['task_index'],method,multiplier,repeat)
                        if key in done: continue
                        config_key=(task_type,method,multiplier)
                        if config_key not in warmed:
                            warm=measure(tasks[0],task_type,method,multiplier,-1,True)
                            print(json.dumps(warm),flush=True)
                            with (args.output_root/('warmup_rank%d.jsonl'%args.rank)).open('a') as f:
                                f.write(json.dumps(warm)+'\n')
                            warmed.add(config_key)
                        if config_key in failed:
                            row=dict(task_type=task_type,task_index=task['task_index'],method=method,multiplier=multiplier,
                                     repeat=repeat,rank=args.rank,status='skipped_after_config_oom',warmup=False)
                        else:
                            row=measure(task,task_type,method,multiplier,repeat,False)
                        with path.open('a') as f:
                            f.write(json.dumps(row)+'\n')
                            f.flush()
                            os.fsync(f.fileno())
                        rows.append(row)
                        done.add(key)
                        print(json.dumps({k:v for k,v in row.items() if k not in ('trace','active_item_batch_by_step')}),flush=True)
    atomic_json(args.output_root/('complete_rank%d.json'%args.rank),dict(complete=True,measurement_records=len(rows),
        successful=sum(r['status']=='ok' for r in rows),oom_configurations=[list(x) for x in sorted(failed)],
        allocation_release_requested=False))


if __name__=='__main__':
    main()
