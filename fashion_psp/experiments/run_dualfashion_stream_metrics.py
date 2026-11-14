"""DualFashion strict28 PFITB candidate pools; atomic metrics, no image files.

Collect complete independent trajectories for offline PSP7/14 and DSP7/21
selection. Never prune candidates whose terminal diagnostics are requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from fashion_psp.experiments.dualfashion_stream_schedule import POLICY, required_steps, seeds
from fashion_psp.evaluation.evaluate_fitb_offline_pools import Dataset, METRICS, Scorer, signature
from fashion_psp.experiments.run_difashion_stream_metrics import MemoryScorer, FIELDS, open_db

ROOT = Path(__file__).resolve().parents[2]
STOP = False


def stop_requested(*unused):
    global STOP
    STOP = True
    print('Pause requested: finishing current metric transaction, then exiting.', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'image-root', 'model-path', 'processed-info-root', 'personal-clip-weights', 'evaluator', 'output-root'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--groups', default='0,1,2')
    p.add_argument('--seed-batch-size', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--decode-batch-size', type=int, default=2)
    p.add_argument('--max-tasks', type=int)
    p.add_argument('--candidate-slots', help='Bounded smoke only: comma-separated zero-based slots for both pools')
    p.add_argument('--rank', type=int, default=int(os.environ.get('SLURM_PROCID', '0')))
    p.add_argument('--world-size', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--verify-scorer', action='store_true')
    p.add_argument('--verify-batch', action='store_true', help='Verify fixed-batch repeatability and first-step agreement; audit BF16 serial drift')
    args = p.parse_args()
    args.groups = [int(g) for g in args.groups.split(',')]
    args.slots = {m: list(range(n)) for m, n in (('bon', 16), ('psp', 32))}
    if args.candidate_slots:
        slots = [int(x) for x in args.candidate_slots.split(',')]
        if not slots or len(slots) != len(set(slots)) or min(slots) < 0 or max(slots) > 31:
            p.error('Smoke slots must be unique in 0..31')
        args.slots = {m: [s for s in slots if s < n] for m, n in (('bon', 16), ('psp', 32))}
        if not all(args.slots.values()) or args.max_tasks is None:
            p.error('Smoke slots require max-tasks and nonempty BoN/PSP slots')
    if not args.groups or len(args.groups) != len(set(args.groups)) or set(args.groups) - {0, 1, 2}:
        p.error('Expected unique groups 0/1/2')
    if any(x < 1 for x in (args.seed_batch_size, args.batch_size, args.decode_batch_size, args.world_size)):
        p.error('Batch sizes and world-size must be positive')
    if not 0 <= args.rank < args.world_size or args.max_tasks is not None and args.max_tasks < 1:
        p.error('Invalid rank or max-tasks')
    return args


def prepare(args):
    import numpy as np
    from diffusers import FlowMatchEulerDiscreteScheduler
    metric_args = SimpleNamespace(model='dualfashion', data_root=args.data_root, image_root=args.image_root,
                                 max_tasks=args.max_tasks, device=args.device, personal_clip_weights=args.personal_clip_weights)
    data = Dataset(metric_args)
    paths = np.load(args.data_root / 'all_item_image_paths.npy', allow_pickle=True)
    for task in data.tasks:
        data.gt(task)
        for item in task['outfit']:
            if item and not (args.image_root / str(paths[item])).is_file():
                raise FileNotFoundError(args.image_root / str(paths[item]))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(args.model_path), subfolder='scheduler')
    scheduler.set_timesteps(28)
    if len(scheduler.timesteps) != 28 or float(scheduler.sigmas[-1]) != 0:
        raise ValueError('Expected native 28-step flow matching, terminal sigma zero')
    required = [args.data_root / x for x in ('processed/fitb_test.npy', 'test_grd_dict.npy', 'all_item_image_paths.npy',
                'id_cate_dict.npy', 'cnn_features_clip.npy', 'processed/test_history_clipembs.npy')]
    required += [args.processed_info_root / 'stage2_ifashion_test/test_preference.npy', args.evaluator, args.personal_clip_weights]
    required += sorted(p for p in args.model_path.rglob('*') if p.is_file())
    sources = [Path(__file__), ROOT / 'fashion_psp/experiments/dualfashion_stream_schedule.py',
               ROOT / 'fashion_psp/experiments/run_difashion_stream_metrics.py',
               ROOT / 'fashion_psp/evaluation/evaluate_fitb_offline_pools.py',
               ROOT / 'fashion_psp/benchmarks/benchmark_dualfashion_parallel_search.py',
               ROOT / 'scripts/export_dualfashion_stream_table.py']
    sources += [ROOT / 'DualFashion-main' / x for x in ('Inference_ifashion_PFITB.py', 'run_psp_ifashion_smoke.py',
                'run_ifashion_gor_greedy_personal.py', 'sd3_modules/stage2_pipeline.py', 'sd3_modules/sd3_model.py')]
    protocol = dict(schema=1, model='dualfashion', task_type='pfitb', task_count=len(data.tasks),
        total_dataset_tasks=data.total, groups=args.groups, methods=['bon', 'psp'], bon_candidates=16, psp_candidates=32,
        slots=args.slots, actual_steps=28, evaluation_policy=POLICY,
        seed_mapping='base(42 bon;2026 psp)+group*1000000+original_task_index*10000+slot',
        policy_replay_nodes={'psp': [7, 14, 28], 'dsp': [7, 21, 28]},
        psp_steps={'1-16': list(range(1,29)), '17-24': [7,14,21,28], '25-32': [7,14,28]},
        metrics={'terminal': list(METRICS), 'intermediate': ['compatibility', 'personal']},
        population='independent full candidate trajectories; PSP/DSP selection replay uses this common pool',
        pruning=False, generated_image_files=0, saved_latents=0, world_size=args.world_size,
        seed_batch_size=args.seed_batch_size, metric_batch_size=args.batch_size, decode_batch_size=args.decode_batch_size,
        precision='generator bfloat16, native floor uint8 pixels; scores FP32; TF32 disabled',
        guidance={'text':8., 'context':7., 'preference':8.}, deterministic_context='VAE mode',
        terminal_image='post-Euler scheduler latent, sigma28=0; intermediate native pre-update flow x0',
        timesteps=scheduler.timesteps.tolist(), sigmas=scheduler.sigmas.tolist(),
        model_path=str(args.model_path.resolve()), image_root=str(args.image_root.resolve()),
        assets=[signature(p) for p in required],
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    return metric_args, data, paths, protocol


def generate(args, metric_args, data, paths, db):
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from transformers import T5TokenizerFast
    sys.path.insert(0, str(ROOT / 'DualFashion-main'))
    from fashion_psp.benchmarks.benchmark_dualfashion_parallel_search import (
        batched_velocity, latents_from_seeds, prompt_for, compute_stage2_context_offset,
        ensure_stage2_modules, restore_stage2_parameters, DualDiffSD3Pipeline, decode_latent, estimate_x0_from_flowmatch)
    done = set(db.execute('SELECT method,group_id,task_index,seed FROM completed'))
    tasks = [t for t in data.tasks if t['task_index'] % args.world_size == args.rank and any(
        (m,g,t['task_index'],s) not in done for g in args.groups for m in ('bon','psp')
        for s in seeds(t['task_index'],g,m,args.slots[m]))]
    if not tasks:
        return True
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','8')))
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device(args.device)
    scorer = MemoryScorer(metric_args, data, args.evaluator)
    if args.verify_scorer and args.rank == 0:
        path = data.gt(data.tasks[0])
        row = dict(task_index=0, step=28, terminal_step=28, image_path=path)
        scorer.memory = {}
        reference = Scorer.score(scorer,[row])[0]
        with Image.open(path) as im:
            actual = scorer.score_images([row],[im.convert('RGB')])[0]
        assert all(abs(reference[k]-actual[k]) < 1e-6 for k in METRICS)
        print('PASS all five native file/in-memory scores within 1e-6',flush=True)
    print(f'Rank {args.rank}: loading DualFashion 0057501 bfloat16 on {device}',flush=True)
    tokenizer = T5TokenizerFast(tokenizer_file=str(args.model_path/'tokenizer/tokenizer.json'), extra_ids=100)
    pipe = DualDiffSD3Pipeline.from_pretrained(str(args.model_path),tokenizer=tokenizer,torch_dtype=torch.bfloat16)
    ensure_stage2_modules(pipe.transformer,pipe.vae.config.latent_channels)
    restore_stage2_parameters(pipe.transformer,str(args.model_path))
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    pipe.tokenizer.pad_token=pipe.tokenizer.eos_token
    pipe.set_sampling_mode('t2i')
    pipe.to(device)
    pipe.vae.enable_slicing()
    categories=np.load(args.data_root/'id_cate_dict.npy',allow_pickle=True).item()
    preferences=np.load(args.processed_info_root/'stage2_ifashion_test/test_preference.npy',allow_pickle=True).item()
    transform=T.Compose([T.Resize(512,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(512),T.ToTensor(),T.Normalize([.5],[.5])])
    infer=SimpleNamespace(max_length=256,text_guidance_scale=8.,context_guidance_scale=7.,preference_guidance_scale=8.)
    insert='INSERT INTO scores ('+','.join(FIELDS)+') VALUES ('+','.join('?' for _ in FIELDS)+')'
    checked_batch=False
    print(f'Rank {args.rank}: models ready; preserved={len(done)}; remaining task shards={len(tasks)}',flush=True)
    with torch.inference_mode():
        for task in tasks:
            if STOP:
                return False
            context_images=[]
            for item in task['outfit']:
                if item:
                    with Image.open(args.image_root/str(paths[item])) as im:
                        context_images.append(transform(im.convert('RGB')))
            pixels=torch.stack(context_images).to(device)
            with torch.autocast(device.type,dtype=torch.bfloat16):
                context=(pipe.vae.encode(pixels).latent_dist.mode()-pipe.vae.config.shift_factor)*pipe.vae.config.scaling_factor
                context=context.unsqueeze(0).to(dtype=pipe.transformer.dtype)
                offset=compute_stage2_context_offset(pipe.transformer,context)
            prompt=prompt_for(pipe,task['uid'],task['category'],categories,preferences,infer,device)
            for group in args.groups:
                for method in ('bon','psp'):
                    pending=[(slot,seed) for slot,seed in zip(args.slots[method],seeds(task['task_index'],group,method,args.slots[method]))
                             if (method,group,task['task_index'],seed) not in done]
                    for start in range(0,len(pending),args.seed_batch_size):
                        if STOP:
                            return False
                        batch=pending[start:start+args.seed_batch_size]
                        began=time.perf_counter()
                        rows,images,scored=[],[],[]
                        def flush():
                            if rows:
                                scored.extend(scorer.score_images(rows,images))
                                rows.clear()
                                images.clear()
                        def add(step,timestep,latent,indices):
                            for begin in range(0,len(indices),args.decode_batch_size):
                                ix=indices[begin:begin+args.decode_batch_size]
                                decoded=decode_latent(pipe,latent[ix])
                                for pos,pixel in zip(ix,decoded):
                                    slot,seed=batch[pos]
                                    values=((pixel.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()
                                    images.append(Image.fromarray(values,mode='RGB'))
                                    rows.append(dict(method=method,group_id=group,task_index=task['task_index'],uid=task['uid'],oid=task['oid'],
                                        candidate_index=slot,seed=seed,step=step,terminal_step=28,scheduler_timestep=float(timestep),
                                        image_kind='terminal_scheduler_latent' if step==28 else 'native_pre_update_flow_x0'))
                                    if len(rows)>=args.batch_size:
                                        flush()
                        latents=latents_from_seeds(pipe,[s for _,s in batch],tuple(context.shape[2:]),device)
                        audit=args.verify_batch and args.rank==0 and not checked_batch and len(batch)>1
                        initial_latents=latents.clone() if audit else None
                        first_velocity=None
                        pipe.scheduler.set_timesteps(28,device=device)
                        calls=[0]
                        hook=pipe.transformer.register_forward_hook(lambda *unused: calls.__setitem__(0,calls[0]+1))
                        try:
                            for step,timestep in enumerate(pipe.scheduler.timesteps,start=1):
                                velocity=batched_velocity(pipe,latents,timestep,prompt,offset,infer)
                                if audit and step==1:
                                    first_velocity=velocity.clone()
                                selected=[i for i,(slot,_) in enumerate(batch) if step in required_steps(method,slot)]
                                prediction=estimate_x0_from_flowmatch(pipe.scheduler,velocity,latents,step-1) if selected and step<28 else None
                                pipe.scheduler._step_index=step-1
                                latents=pipe.scheduler.step(velocity,timestep,latents,return_dict=False)[0].detach()
                                if selected:
                                    add(step,timestep,latents if step==28 else prediction,selected)
                            flush()
                        finally:
                            hook.remove()
                        if calls[0]!=28:
                            raise ValueError(f'Expected 28 transformer launches, got {calls[0]}')
                        if audit:
                            serial=latents_from_seeds(pipe,[batch[0][1]],tuple(context.shape[2:]),device)
                            torch.testing.assert_close(initial_latents[:1],serial,rtol=0,atol=0)
                            pipe.scheduler.set_timesteps(28,device=device)
                            first_serial_velocity=None
                            for idx,timestep in enumerate(pipe.scheduler.timesteps):
                                velocity=batched_velocity(pipe,serial,timestep,prompt,offset,infer)
                                if idx==0:
                                    first_serial_velocity=velocity.clone()
                                pipe.scheduler._step_index=idx
                                serial=pipe.scheduler.step(velocity,timestep,serial,return_dict=False)[0]
                            delta=float((latents[:1].float()-serial.float()).abs().max())
                            cosine=float(torch.nn.functional.cosine_similarity(first_velocity[:1].float().flatten(),first_serial_velocity.float().flatten(),dim=0))
                            if cosine<.999:
                                raise ValueError('Batched/serial first-step velocity disagrees: '+str(cosine))
                            replay=latents_from_seeds(pipe,[s for _,s in batch],tuple(context.shape[2:]),device)
                            pipe.scheduler.set_timesteps(28,device=device)
                            for idx,timestep in enumerate(pipe.scheduler.timesteps):
                                velocity=batched_velocity(pipe,replay,timestep,prompt,offset,infer)
                                pipe.scheduler._step_index=idx
                                replay=pipe.scheduler.step(velocity,timestep,replay,return_dict=False)[0]
                            torch.testing.assert_close(latents,replay,rtol=0,atol=0)
                            report=dict(verification='fixed_batch_repeatability_and_serial_audit',seed=batch[0][1],
                                fixed_batch_bitwise_repeatable=True,initial_seed_latents_identical=True,
                                first_step_velocity_cosine=cosine,serial_vs_batch_terminal_max_abs_difference=delta,
                                serial_vs_batch_terminal_relative_l2=float((latents[:1].float()-serial.float()).norm()/serial.float().norm()),
                                note='BF16 batched/serial rounding can accumulate through28 steps; all production pools use a frozen batch layout.')
                            (args.output_root/'batch_verification.json').write_text(json.dumps(report,indent=2)+'\n')
                            print(json.dumps(report),flush=True)
                            checked_batch=True
                        for slot,seed in batch:
                            subset=[r for r in scored if r['seed']==seed]
                            if [r['step'] for r in subset]!=list(required_steps(method,slot)):
                                raise ValueError('Incomplete/duplicate per-seed metric steps')
                        elapsed=time.perf_counter()-began
                        with db:
                            db.executemany(insert,[tuple(r[k] for k in FIELDS) for r in scored])
                            db.executemany('INSERT INTO completed VALUES (?,?,?,?,?,?)',[
                                (method,group,task['task_index'],seed,len(required_steps(method,slot)),elapsed/len(batch)) for slot,seed in batch])
                        done.update((method,group,task['task_index'],seed) for _,seed in batch)
                        print(json.dumps(dict(rank=args.rank,task=task['task_index'],group=group,method=method,
                            seeds=[s for _,s in batch],metric_rows=len(scored),seconds=round(elapsed,3),completed_candidates=len(done),
                            gpu_peak_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2))),flush=True)
    return True


def main():
    args=parse_args()
    signal.signal(signal.SIGTERM,stop_requested)
    signal.signal(signal.SIGINT,stop_requested)
    metric_args,data,paths,protocol=prepare(args)
    if args.preflight_only:
        print(json.dumps(protocol,indent=2),flush=True)
        return
    args.output_root.mkdir(parents=True,exist_ok=True)
    db=open_db(args.output_root/f'metrics_rank{args.rank}.sqlite')
    try:
        saved=db.execute('SELECT json FROM protocol').fetchall()
        if saved and (len(saved)!=1 or json.loads(saved[0][0])!=protocol):
            raise ValueError('Frozen DualFashion generation/scoring contract changed; incompatible resume refused')
        if not saved:
            with db:
                db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol,sort_keys=True),))
        finished=generate(args,metric_args,data,paths,db)
        result=dict(rank=args.rank,complete=finished,completed_candidates=db.execute('SELECT COUNT(*) FROM completed').fetchone()[0],
                    time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),allocation_release_requested=False)
        (args.output_root/f'worker_state_rank{args.rank}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    finally:
        db.close()


if __name__=='__main__':
    main()
