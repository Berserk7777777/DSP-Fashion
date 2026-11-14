"""Online BF16 DualFashion search: exact budgets, streaming numeric results only.

GOR follows the released native autoregressive item search (four items, selected
generated context only). Its runtime covers all four items. It is not DiFashion's
joint four-slot denoiser. All currently live candidates of an item are batched.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from fashion_psp.benchmarks.dualfashion_efficiency_policy import configurations, particle_steps, policy, task_shard

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'image-root', 'model-path', 'processed-info-root', 'personal-clip-weights', 'output-root'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--rank', type=int, default=int(os.environ.get('SLURM_PROCID', '0')))
    p.add_argument('--world-size', type=int, default=4)
    p.add_argument('--tasks', type=int, default=12)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--sample-seed', type=int, default=20261112)
    p.add_argument('--seed-base', type=int, default=2026)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--transformer-microbatch', type=int, default=0)
    p.add_argument('--retry-failures-from', type=Path)
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size or min(args.tasks, args.repeats) < 1 or args.transformer_microbatch < 0:
        p.error('Invalid rank/tasks/repeats/microbatch')
    return args


def prepare(args):
    import numpy as np
    fitb = np.load(args.data_root/'processed/fitb_test.npy', allow_pickle=True).item()
    truth = np.load(args.data_root/'test_grd_dict.npy', allow_pickle=True).item()
    total = len(fitb['uids'])
    indices = sorted(random.Random(args.sample_seed).sample(range(total), args.tasks))
    history = np.load(args.data_root/'processed/test_history_clipembs.npy', allow_pickle=True).item()
    for task in indices:
        assert int(fitb['uids'][task]) == int(truth['uids'][task])
        assert list(fitb['category'][task]) == list(truth['category'][task])
        assert list(fitb['outfits'][task]).count(0) == 1
        assert len(truth['category'][task]) == 4
        uid = int(fitb['uids'][task])
        user = history.get(uid, history.get(str(uid), {}))
        for category in truth['category'][task]:
            value = user.get(int(category), user.get(str(int(category))))
            if value is None or not np.isfinite(value).all() or not np.linalg.norm(value):
                raise ValueError('Missing Personal history for task '+str(task))
    configs = configurations()
    assigned_tasks = task_shard(indices, args.rank, args.world_size)
    assigned_configs = configs
    if args.smoke:
        # Bounded end-to-end check on four distinct sampled tasks. Each full
        # policy also has its own unrecorded warmup and strict budget checks.
        assigned_tasks = indices[args.rank:args.rank+1]
        assigned_configs = [('bon',2)]
    retry = None
    if args.retry_failures_from:
        # Each finished shard retries its own failures. Other shards may still
        # be appending their baseline, so never read another live JSONL here.
        p = args.retry_failures_from/('measurements_rank%d.jsonl'%args.rank)
        rows = [json.loads(s) for s in p.read_text().splitlines() if s]
        retry = {(r['task_type'], r['method'], r['multiplier']) for r in rows if r['status'] != 'ok'}
    sources = [Path(__file__), ROOT/'fashion_psp/benchmarks/dualfashion_efficiency_policy.py',
               ROOT/'fashion_psp/benchmarks/benchmark_dualfashion_parallel_search.py']
    sources += [ROOT/'DualFashion-main'/n for n in ('Inference_ifashion_PFITB.py', 'run_psp_ifashion_smoke.py',
                'run_ifashion_gor_greedy_personal.py', 'sd3_modules/stage2_pipeline.py', 'sd3_modules/sd3_model.py')]
    assets = [args.data_root/n for n in ('processed/fitb_test.npy', 'test_grd_dict.npy', 'processed/test_history_clipembs.npy')]
    assets += [args.personal_clip_weights, args.processed_info_root/'stage2_ifashion_test/test_preference.npy']
    assets += sorted(p for p in args.model_path.rglob('*') if p.is_file())
    contract = dict(schema=1, backbone='DualFashion', actual_steps=28, tasks_per_suite=args.tasks,
        task_indices=indices, assigned_tasks=assigned_tasks, assigned_configs=assigned_configs,
        sample_seed=args.sample_seed, repeats=args.repeats, seed_base=args.seed_base, smoke=args.smoke,
        seed_mapping='base + task_index*10000 + item_position*100 + slot; nested across methods, repeats',
        policies={m+'_'+str(n):dict(initial_seeds=policy(m,n)[0], nodes=policy(m,n)[1],
            particle_steps=particle_steps(*policy(m,n))) for m,n in configs},
        task_types=['pfitb','gor'], gor='Native autoregressive four-item search; canonical category order; '
        'each selected generated item becomes context for later items; no GT images/item IDs used for GOR',
        gor_comparison='DiFashion generates four slots jointly; compare full-outfit end-to-end time, with different native decoding architectures',
        reward='FP32 frozen Personal, native floor uint8 pixels; current item only',
        reward_weight_loading='Direct checkpoint to FP32; no half-precision round trip; conv1 exact audit',
        generation='BF16 native flow matching; no TF32; one tensor batch of live particles',
        guidance=dict(text=8., context=7., preference=8.), cpu_offload=False,
        decode_microbatch=4, reward_microbatch=16, transformer_microbatch=args.transformer_microbatch,
        allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default'),
        timing='CUDA synchronized end-to-end: input load/encode, text prompts, all reached decode/reward/prune; '
               'excludes model load, warmup, output serialization',
        memory='CUDA peak allocated/reserved includes resident generator, text encoder and FP32 reward',
        terminal_image='post-Euler scheduler latent; intermediate pre-update native flow x0',
        rank=args.rank, world_size=args.world_size, retry_failures_from=str(args.retry_failures_from) if retry is not None else None,
        retry_configurations=sorted(retry) if retry is not None else None,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        assets=[dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in assets],
        generated_images_saved=0, saved_latents=0, allocation_release_requested=False)
    return fitb, truth, history, assigned_tasks, assigned_configs, retry, contract


class Engine:
    def __init__(self, args, fitb, truth, history):
        import numpy as np
        import torch
        from torchvision import transforms as T
        from transformers import T5TokenizerFast
        from fashion_psp.benchmarks import benchmark_dualfashion_parallel_search as native
        self.args, self.native, self.fitb, self.truth, self.history = args, native, fitb, truth, history
        self.device = torch.device('cuda:0')
        tokenizer = T5TokenizerFast(tokenizer_file=str(args.model_path/'tokenizer/tokenizer.json'), extra_ids=100)
        self.pipe = native.DualDiffSD3Pipeline.from_pretrained(str(args.model_path), tokenizer=tokenizer, torch_dtype=torch.bfloat16)
        native.ensure_stage2_modules(self.pipe.transformer, self.pipe.vae.config.latent_channels)
        native.restore_stage2_parameters(self.pipe.transformer, str(args.model_path))
        self.pipe.tokenizer.pad_token = self.pipe.tokenizer.eos_token
        self.pipe.set_sampling_mode('t2i')
        self.pipe.to(self.device)
        for model in (self.pipe.transformer, self.pipe.text_encoder, self.pipe.vae):
            model.eval().requires_grad_(False)
        self.pipe.vae.enable_slicing()
        # Do not use native.load_personal_clip: it halves the weights before
        # returning, irreversibly rounding them even if later cast to FP32.
        import open_clip
        from safetensors.torch import load_file
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms('ViT-H-14',pretrained=None)
        self.clip.load_state_dict(load_file(str(args.personal_clip_weights),device='cpu'),strict=True)
        self.clip = self.clip.to(self.device).float().eval().requires_grad_(False)
        from safetensors import safe_open
        with safe_open(str(args.personal_clip_weights),framework='pt',device='cpu') as checkpoint:
            reference = checkpoint.get_tensor('visual.conv1.weight').float()
        if self.clip.visual.conv1.weight.dtype != torch.float32 or not torch.equal(self.clip.visual.conv1.weight.detach().cpu(),reference):
            raise ValueError('Personal reward weights differ from the direct FP32 checkpoint')
        print('PASS direct FP32 Personal conv1 weights exactly match checkpoint',flush=True)
        self.category_names = np.load(args.data_root/'id_cate_dict.npy', allow_pickle=True).item()
        self.preferences = np.load(args.processed_info_root/'stage2_ifashion_test/test_preference.npy', allow_pickle=True).item()
        self.image_paths = np.load(args.data_root/'all_item_image_paths.npy', allow_pickle=True)
        self.transform = T.Compose([T.Resize(512, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(512),
                                    T.ToTensor(), T.Normalize([.5], [.5])])
        self.infer = SimpleNamespace(max_length=256,text_guidance_scale=8.,context_guidance_scale=7.,
            preference_guidance_scale=8.,resolution=512,image_root=args.image_root)
        self.events = []
        self.batches = []
        self.transformer_calls = 0
        forward = self.pipe.transformer.forward
        size = args.transformer_microbatch
        def chunked(*positional, **kwargs):
                if positional:
                    raise ValueError('Expected named transformer inputs')
                batch = kwargs['hidden_states'].shape[0]
                if not size or batch <= size:
                    self.transformer_calls += 1
                    return forward(**kwargs)
                outputs = []
                for start in range(0, batch, size):
                    sub = {k:(v[start:start+size] if torch.is_tensor(v) and v.ndim and v.shape[0] == batch else v)
                           for k,v in kwargs.items()}
                    self.transformer_calls += 1
                    outputs.append(forward(**sub)[0])
                return (torch.cat(outputs),)
        self.pipe.transformer.forward = chunked

    def score(self, uid, category, latents):
        import numpy as np
        import torch
        import torch.nn.functional as F
        from torchvision.transforms.functional import to_pil_image
        torch.cuda.synchronize()
        started = time.perf_counter()
        images = []
        slicing = self.pipe.vae.use_slicing
        self.pipe.vae.disable_slicing()
        try:
            for chunk in latents.split(4):
                decoded = self.native.decode_latent(self.pipe, chunk)
                images.extend(to_pil_image(((im+1)/2).clamp(0,1).float()) for im in decoded)
        finally:
            if slicing:
                self.pipe.vae.enable_slicing()
        torch.cuda.synchronize()
        decode_s = time.perf_counter()-started
        started = time.perf_counter()
        user = self.history.get(uid, self.history.get(str(uid), {}))
        target = user.get(category, user.get(str(category)))
        target = F.normalize(torch.as_tensor(np.asarray(target,dtype=np.float32).reshape(-1),device=self.device),dim=0)
        values = []
        with torch.autocast('cuda', enabled=False):
            for begin in range(0,len(images),16):
                pixels = torch.stack([self.preprocess(im) for im in images[begin:begin+16]]).to(self.device)
                features = F.normalize(self.clip.encode_image(pixels).float(),dim=-1)
                values.extend((100*(features@target)).cpu().tolist())
        torch.cuda.synchronize()
        return values, decode_s, time.perf_counter()-started

    def search(self, task, item_position, uid, category, context, prompt, method, multiplier):
        import torch
        initial, nodes = policy(method,multiplier)
        nodes = dict(nodes)
        alive = [self.args.seed_base+task*10000+item_position*100+i for i in range(initial)]
        latents = self.native.latents_from_seeds(self.pipe,alive,tuple(context.shape[2:]),self.device)
        offset = self.native.compute_stage2_context_offset(self.pipe.transformer,context)
        self.pipe.scheduler.set_timesteps(28,device=self.device)
        trace = []
        generation_s = decode_s = reward_s = prune_s = 0.
        batches = []
        events = []
        for step,timestep in enumerate(self.pipe.scheduler.timesteps,start=1):
            n = len(alive)
            batches.append(n)
            torch.cuda.synchronize()
            began = time.perf_counter()
            first,last = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            first.record()
            velocity = self.native.batched_velocity(self.pipe,latents,timestep,prompt,offset,self.infer)
            last.record()
            events.append((first,last))
            prediction = self.native.estimate_x0_from_flowmatch(self.pipe.scheduler,velocity,latents,step-1) if step in nodes and step<28 else None
            self.pipe.scheduler._step_index = step-1
            latents = self.pipe.scheduler.step(velocity,timestep,latents,return_dict=False)[0].detach()
            torch.cuda.synchronize()
            generation_s += time.perf_counter()-began
            del velocity
            if step not in nodes:
                continue
            scores,ds,rs = self.score(uid,category,latents if step==28 else prediction)
            del prediction
            if len(scores)!=n or not all(math.isfinite(s) for s in scores):
                raise ValueError('Nonfinite or incomplete online reward')
            decode_s += ds
            reward_s += rs
            began = time.perf_counter()
            indices = sorted(sorted(range(n),key=lambda i:(-scores[i],alive[i]))[:nodes[step]],key=lambda i:alive[i])
            trace.append(dict(item_position=item_position,step=step,seeds_before=alive,scores=scores,
                              seeds_after=[alive[i] for i in indices]))
            latents = latents[indices].detach()
            alive = [alive[i] for i in indices]
            torch.cuda.synchronize()
            prune_s += time.perf_counter()-began
        expected = particle_steps(*policy(method,multiplier))
        if len(batches)!=28 or sum(batches)!=expected:
            raise ValueError('Actual transformer particle budget differs from protocol')
        return latents[:1], dict(generation_s=generation_s,decode_s=decode_s,reward_s=reward_s,prune_s=prune_s,
            unet_cuda_s=sum(a.elapsed_time(b) for a,b in events)/1000,trace=trace,
            active_item_batch_by_step=batches,selected_seed=alive[0],
            selected_personal=trace[-1]['scores'][trace[-1]['seeds_before'].index(alive[0])])

    def run(self, task, task_type, method, multiplier):
        import torch
        torch.cuda.synchronize()
        began = time.perf_counter()
        self.transformer_calls = 0
        phases = []
        if task_type == 'pfitb':
            uid,category,prompt,context = self.native.fitb_context(self.pipe,task,self.fitb,self.truth,
                self.category_names,self.preferences,self.image_paths,self.infer,self.device,self.transform)
            _,phase = self.search(task,0,uid,category,context,prompt,method,multiplier)
            phases.append(phase)
        else:
            uid = int(self.truth['uids'][task])
            shape = (1,1,self.pipe.vae.config.latent_channels,512//self.pipe.vae_scale_factor,512//self.pipe.vae_scale_factor)
            context = torch.zeros(shape,device=self.device,dtype=self.pipe.transformer.dtype)
            selected = []
            for position,category in enumerate(self.truth['category'][task]):
                category = int(category)
                prompt = self.native.prompt_for(self.pipe,uid,category,self.category_names,self.preferences,self.infer,self.device)
                final,phase = self.search(task,position,uid,category,context,prompt,method,multiplier)
                phases.append(phase)
                selected.append(final)
                context = torch.stack(selected[-3:],dim=1)
        torch.cuda.synchronize()
        runtime = time.perf_counter()-began
        items = len(phases)
        size = self.args.transformer_microbatch
        batches = [n for p in phases for n in p['active_item_batch_by_step']]
        result = dict(runtime_s=runtime,initial_seeds=policy(method,multiplier)[0],
            particle_steps=particle_steps(*policy(method,multiplier)),item_particle_steps=sum(batches),
            generated_items=items,logical_denoise_steps=28*items,
            transformer_launches=self.transformer_calls,
            transformer_microbatch=size,allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'),
            selected_seeds=[p['selected_seed'] for p in phases],
            selected_personal=sum(p['selected_personal'] for p in phases)/items,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            active_item_batch_by_step=batches,trace=[t for p in phases for t in p['trace']])
        for field in ('generation_s','decode_s','reward_s','prune_s','unet_cuda_s'):
            result[field] = sum(p[field] for p in phases)
        if result['item_particle_steps'] != multiplier*28*items:
            raise ValueError('End-to-end particle budget mismatch')
        expected_calls = sum(math.ceil(4*n/size) if size else 1 for n in batches)
        if self.transformer_calls != expected_calls:
            raise ValueError('Actual physical transformer launches differ from planned chunks')
        return result


def main():
    args = parse_args()
    sys.path.insert(0,str(ROOT/'DualFashion-main'))
    import numpy as np
    import torch
    fitb,truth,history,tasks,configs,retry,contract = prepare(args)
    if args.preflight_only:
        print(json.dumps(contract,indent=2),flush=True)
        return
    args.output_root.mkdir(parents=True,exist_ok=True)
    config = args.output_root/('config_rank%d.json'%args.rank)
    if config.exists() and json.loads(config.read_text()) != json.loads(json.dumps(contract)):
        raise ValueError('Contract changed; use separate output root')
    atomic_json(config,contract)
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True,warn_only=True)
    print('Loading native DualFashion and FP32 reward',flush=True)
    engine = Engine(args,fitb,truth,history)
    print('Models ready; tasks='+str(tasks),flush=True)
    path = args.output_root/('measurements_rank%d.jsonl'%args.rank)
    rows = [json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []
    done = {(r['task_type'],r['task_index'],r['method'],r['multiplier'],r['repeat']) for r in rows}
    warmed, failed = set(), set()
    def measure(task,kind,method,multiplier,repeat,warmup):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = dict(task_type=kind,task_index=task,uid=int(truth['uids'][task]),oid=int(truth['oids'][task]),
            method=method,multiplier=multiplier,repeat=repeat,rank=args.rank,warmup=warmup,
            suite='bon_extra' if method=='bon' and multiplier in (3,6,12,24) else 'main',
            device=torch.cuda.get_device_name(),job_id=os.environ.get('SLURM_JOB_ID'),
            gpu_binding=os.environ.get('CUDA_VISIBLE_DEVICES'),precision='BF16 generator / FP32 Personal',
            allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF','default'),transformer_microbatch=args.transformer_microbatch)
        try:
            with torch.inference_mode():
                row.update(status='ok',**engine.run(task,kind,method,multiplier))
        except torch.cuda.OutOfMemoryError as exc:
            row.update(status='oom',error=str(exc),runtime_s=None,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            failed.add((kind,method,multiplier))
        return row
    for kind in ('pfitb','gor'):
        for task in tasks:
            for repeat in range(args.repeats):
                order = list(configs)
                random.Random(args.sample_seed+task*100+repeat).shuffle(order)
                for method,multiplier in order:
                    key = (kind,task,method,multiplier,repeat)
                    config_key = (kind,method,multiplier)
                    if key in done or retry is not None and config_key not in retry:
                        continue
                    if config_key not in warmed:
                        warm = measure(tasks[0],kind,method,multiplier,-1,True)
                        with (args.output_root/('warmup_rank%d.jsonl'%args.rank)).open('a') as f:
                            f.write(json.dumps(warm)+'\n')
                        print(json.dumps({k:v for k,v in warm.items() if k not in ('trace','active_item_batch_by_step')}),flush=True)
                        warmed.add(config_key)
                    if config_key in failed:
                        row = dict(task_type=kind,task_index=task,method=method,multiplier=multiplier,repeat=repeat,
                            rank=args.rank,status='skipped_after_config_oom',warmup=False)
                    else:
                        row = measure(task,kind,method,multiplier,repeat,False)
                    with path.open('a') as f:
                        f.write(json.dumps(row)+'\n')
                        f.flush()
                        os.fsync(f.fileno())
                    done.add(key)
                    rows.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k not in ('trace','active_item_batch_by_step')}),flush=True)
    atomic_json(args.output_root/('complete_rank%d.json'%args.rank),dict(complete=True,measurement_records=len(rows),
        successful=sum(r['status']=='ok' for r in rows),oom_configurations=sorted(failed),allocation_release_requested=False))


if __name__ == '__main__':
    main()
