"""Resume the frozen collector with 16 full PSP seeds and a sparse evaluation tail.

Original protocol/source and existing metrics stay untouched. Every newly
committed candidate records its evaluation plan in the same atomic transaction.
"""
from __future__ import annotations
import json
import os
import time
from fashion_psp.experiments.run_difashion_stream_metrics import (
    ROOT, FIELDS, METRICS, Scorer, MemoryScorer, candidate_seeds, open_db, parse_args, prepare)
from fashion_psp.experiments.stream_metric_schedule import SPARSE, required_steps, register_plan

def generate(args, metric_args, data, tasks, db, plan_id):
    import logging
    import numpy as np
    import torch
    from diffusers import UNet2DConditionModel
    from diffusers.training_utils import EMAModel
    from torchvision import transforms
    from collect_ifashion_fitb_candidates import DiFashion, MutualEncoder, data_utils, make_model_args
    completed = set(db.execute('SELECT method,group_id,task_index,seed FROM completed'))
    tasks = [t for t in tasks if t['task_index'] % args.world_size == args.rank and any(
        (m,g,t['task_index'],s) not in completed for g in args.groups for m in args.methods
        for s in candidate_seeds(t['task_index'],42 if m=='bon' else 2026,g,
                                args.bon_candidates if m=='bon' else args.psp_candidates))]
    if not tasks:
        print(f'Rank {args.rank}: all assigned candidates already complete; no GPU models loaded.',flush=True)
        return
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    device = torch.device(args.device)
    print(f'Rank {args.rank}: loading FP32 metric models on {device}',flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    # Scorer configures deterministic FP32 evaluation for both models.
    scorer = MemoryScorer(metric_args, data, args.evaluator)
    if args.verify_scorer and args.rank == 0:
        from PIL import Image
        reference_task = data.tasks[0]
        reference_path = data.gt(reference_task)
        reference_row = dict(task_index=0,step=50,terminal_step=50,image_path=reference_path)
        scorer.memory = {}
        reference = Scorer.score(scorer,[reference_row])[0]
        with Image.open(reference_path) as image:
            actual = scorer.score_images([reference_row],[image.convert('RGB')])[0]
        if any(abs(actual[k]-reference[k]) > 1e-6 for k in METRICS):
            raise AssertionError('In-memory metrics differ from native file scorer')
        print('PASS native scorer equivalence, five metrics within 1e-6, no image output',flush=True)
    category_ids = np.load(metric_args.data_root/'new_id_cate_dict.npy', allow_pickle=True).item()
    model = DiFashion(make_model_args(args), logging.getLogger('stream_metrics'), len(category_ids), device).to(device)
    model.vae.enable_slicing()
    for name, cls, target in (('unet_ema',UNet2DConditionModel,model.unet), ('fashion_encoder_ema',MutualEncoder,model.fashion_encoder)):
        ema = EMAModel.from_pretrained(str(args.checkpoint_root/'checkpoint-15000'/name), cls)
        ema.copy_to(target.parameters())
        del ema
    model.eval()
    print(f'Rank {args.rank}: DiFashion loaded; seeds={args.seed_batch_size}, metric batch={args.batch_size}, decode batch={args.decode_batch_size}',flush=True)
    paths = np.load(metric_args.data_root/'new_all_item_image_paths.npy', allow_pickle=True)
    dataset = data_utils.ImagePathDataset(str(args.image_root), paths, transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512), transforms.ToTensor()]), do_normalize=True)
    history = np.load(metric_args.data_root/'processed/test_hist_latents.npy', allow_pickle=True).item()
    insert = 'INSERT INTO scores ('+','.join(FIELDS)+') VALUES ('+','.join('?' for _ in FIELDS)+')'
    with torch.inference_mode():
        for task in tasks:
            if task['task_index'] % args.world_size != args.rank:
                continue
            pixels = torch.stack([dataset[int(i)] for i in task['outfit']]).to(device)
            with torch.autocast(device.type, dtype=torch.float16):
                outfit_latents = model.vae.encode(pixels).latent_dist.mode() * model.vae.config.scaling_factor
            blank = int(np.flatnonzero(task['outfit'] == 0)[0])
            null_latent = outfit_latents[blank]
            for group in args.groups:
                for method in args.methods:
                    count = args.bon_candidates if method == 'bon' else args.psp_candidates
                    seeds = candidate_seeds(task['task_index'], 42 if method == 'bon' else 2026, group, count)
                    pending = [(slot,seed) for slot,seed in enumerate(seeds) if (method,group,task['task_index'],seed) not in completed]
                    for start in range(0,len(pending),args.seed_batch_size):
                        batch = pending[start:start+args.seed_batch_size]
                        n = len(batch)
                        began = time.perf_counter()
                        rows, images, scored, observed = [], [], [], []
                        def flush():
                            if rows:
                                scored.extend(scorer.score_images(rows, images))
                                rows.clear()
                                images.clear()
                        def add(step, timestep, views, kind, selected=None):
                            selected = batch if selected is None else selected
                            if len(views) != len(selected):
                                raise ValueError('Decoded image count differs from seed batch')
                            for (slot,seed), image in zip(selected,views):
                                rows.append(dict(method=method, group_id=group, task_index=task['task_index'],
                                    uid=task['uid'], oid=task['oid'], candidate_index=slot, seed=seed,
                                    step=step, terminal_step=50, scheduler_timestep=timestep, image_kind=kind))
                                images.append(image)
                                if len(rows) >= args.batch_size:
                                    flush()
                        def callback(index,timestep,before,noise,prediction,after):
                            observed.append(int(timestep))
                            selected_indices = [i for i,(slot,seed) in enumerate(batch)
                                                if index+1 in required_steps(method,slot,SPARSE)]
                            if method == 'psp' and index+1 < 50 and selected_indices:
                                views = []
                                # Decode a bounded microbatch together, then restore native
                                # slicing for the terminal pipeline decode.
                                slicing = model.vae.use_slicing
                                model.vae.disable_slicing()
                                try:
                                    for chunk in prediction[selected_indices].split(args.decode_batch_size):
                                        decoded = model.vae.decode(chunk/model.vae.config.scaling_factor, return_dict=False)[0]
                                        views.extend(model.image_processor.postprocess(decoded,output_type='pil',do_denormalize=[True]*len(chunk)))
                                finally:
                                    if slicing:
                                        model.vae.enable_slicing()
                                add(index+1,int(timestep),views,'native_pre_update_x_prediction',
                                    [batch[i] for i in selected_indices])
                        calls = [0]
                        def counter(*unused):
                            calls[0] += 1
                        hook = model.unet.register_forward_hook(counter)
                        try:
                            with torch.autocast(device.type, dtype=torch.float16):
                                result, initial = model.fashion_generation(
                                    torch.full((n,),task['uid'],device=device), torch.full((n,),task['oid'],device=device),
                                    torch.as_tensor(task['input_ids'],device=device).unsqueeze(0).repeat(n,1,1),
                                    torch.as_tensor(task['outfit'],device=device).unsqueeze(0).repeat(n,1), None,
                                    torch.as_tensor(task['category'],device=device).unsqueeze(0).repeat(n,1), history,
                                    num_inference_steps=49, category_guidance_scale=12.,hist_guidance_scale=4.,mutual_guidance_scale=5.,
                                    outfit_latents=outfit_latents.repeat(n,1,1,1),null_latent=null_latent,
                                    generator=[torch.Generator(device=device).manual_seed(seed) for _,seed in batch],
                                    output_type='pil',return_dict=False,step_callback=callback)
                            if calls[0] != 50 or len(observed) != 50:
                                raise ValueError(f'Expected 50 actual calls, got {calls[0]}/{len(observed)}')
                            add(50,observed[-1],result[task['uid']][task['oid']]['images'],'terminal_scheduler_latent')
                            flush()
                            for slot,seed in batch:
                                expected = set(required_steps(method,slot,SPARSE))
                                candidate = [r for r in scored if r['seed'] == seed]
                                if len(candidate) != len(expected) or {r['step'] for r in candidate} != expected:
                                    raise ValueError('Incomplete candidate scores')
                            # One durable transaction; interrupted batches are regenerated, never partially reused.
                            with db:
                                db.executemany(insert,[tuple(r[k] for k in FIELDS) for r in scored])
                                db.executemany('INSERT INTO completed VALUES (?,?,?,?,?,?)',[
                                    (method,group,task['task_index'],seed,len(required_steps(method,slot,SPARSE)),
                                     (time.perf_counter()-began)/n) for slot,seed in batch])
                                db.executemany('INSERT INTO candidate_plans VALUES (?,?,?,?,?)',[
                                    (method,group,task['task_index'],seed,plan_id) for _,seed in batch])
                            completed.update((method,group,task['task_index'],seed) for _,seed in batch)
                            print(json.dumps(dict(rank=args.rank,task=task['task_index'],group=group,method=method,
                                evaluation_policy=SPARSE,seeds=[s for _,s in batch],metric_rows=len(scored),seconds=round(time.perf_counter()-began,3),
                                completed_candidates=len(completed),gpu_peak_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2))),flush=True)
                            del result, initial
                        finally:
                            hook.remove()


def main():
    args = parse_args()
    if args.export_only:
        from scripts.export_difashion_stream_table import export
        export(args.output_root, args.require_complete)
        return
    print(f'Rank {args.rank}: validating frozen generation protocol; evaluation={SPARSE}',flush=True)
    metric_args, data, tasks, protocol = prepare(args)
    if args.preflight_only:
        print(json.dumps(protocol,indent=2),flush=True)
        return
    args.output_root.mkdir(parents=True,exist_ok=True)
    db = open_db(args.output_root/f'metrics_rank{args.rank}.sqlite')
    try:
        saved = db.execute('SELECT json FROM protocol').fetchone()
        if saved and json.loads(saved[0]) != protocol:
            raise ValueError('Frozen generation protocol changed; refusing incompatible resume')
        if saved is None:
            with db:
                db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol,sort_keys=True),))
        plan_id = register_plan(db, ROOT)
        print(f'Rank {args.rank}: preserved {db.execute("SELECT COUNT(*) FROM completed").fetchone()[0]} completed candidates; plan={plan_id}',flush=True)
        generate(args,metric_args,data,tasks,db,plan_id)
    finally:
        db.close()


if __name__ == '__main__':
    main()
