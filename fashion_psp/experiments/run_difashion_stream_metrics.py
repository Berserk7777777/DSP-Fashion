"""Strict 50-call full candidate pools with in-memory images and atomic metric shards.

Each GPU owns a disjoint task shard. No generated image or latent is written.
Reuses the offline scorer for identical FP32 metric definitions/preprocessing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'DiFashion-main/tools'))

from fashion_psp.evaluation.evaluate_fitb_offline_pools import Dataset, Scorer, METRICS, signature
from fashion_psp.experiments.run_difashion_fitb_16seed_offline_cache import candidate_seeds

FIELDS = ('method', 'group_id', 'task_index', 'uid', 'oid', 'candidate_index', 'seed',
          'step', 'scheduler_timestep', 'image_kind', *METRICS)
KEY = ('method', 'group_id', 'task_index', 'seed')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True, help='Prepared DiFashion metadata view, containing ifashion/.')
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--checkpoint-root', type=Path, required=True)
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--personal-clip-weights', type=Path, required=True)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--groups', default='0,1,2')
    p.add_argument('--methods', default='bon,psp')
    p.add_argument('--bon-candidates', type=int, default=16)
    p.add_argument('--psp-candidates', type=int, default=32)
    p.add_argument('--seed-batch-size', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=8, help='FP32 metric batch size.')
    p.add_argument('--decode-batch-size', type=int, default=1, help='Intermediate VAE decode microbatch.')
    p.add_argument('--max-tasks', type=int)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--export-only', action='store_true')
    p.add_argument('--require-complete', action='store_true')
    p.add_argument('--verify-scorer', action='store_true', help='Smoke check native file versus in-memory metrics.')
    args = p.parse_args()
    args.groups = [int(g) for g in args.groups.split(',')]
    args.methods = args.methods.split(',')
    if (len(set(args.groups)) != len(args.groups) or not args.groups or set(args.groups)-{0,1,2}
            or len(set(args.methods)) != len(args.methods) or not args.methods or set(args.methods)-{'bon','psp'}):
        p.error('Expected unique groups 0,1,2 and methods bon,psp')
    for key in ('world_size', 'bon_candidates', 'psp_candidates', 'seed_batch_size', 'batch_size','decode_batch_size'):
        if getattr(args, key) < 1:
            p.error(f'{key} must be positive')
    if not 0 <= args.rank < args.world_size or args.max_tasks is not None and args.max_tasks < 1:
        p.error('Invalid rank or task limit')
    if args.bon_candidates > 16 or args.psp_candidates > 32:
        p.error('Protocol supports BoN <=16 and PSP <=32')
    return args


class MemoryScorer(Scorer):
    def score_images(self, rows, images):
        if len(rows) != len(images):
            raise ValueError('Image/metric row count mismatch')
        self.memory = {f'memory:{i}': image for i, image in enumerate(images)}
        try:
            # Callbacks execute inside diffusion autocast: explicitly restore FP32 metrics.
            with self.torch.autocast(self.device.type, enabled=False):
                return super().score([{**r, 'image_path': f'memory:{i}'} for i, r in enumerate(rows)])
        finally:
            self.memory.clear()

    def pixels(self, paths, lpips=False):
        from PIL import Image
        tensors = []
        for path in paths:
            if path in self.memory:
                rgb = self.memory[path].convert('RGB')
            else:
                with Image.open(path) as image:
                    rgb = image.convert('RGB')
            tensors.append(self.torch.from_numpy(self.np.asarray(rgb, dtype=self.np.float32) / 127.5 - 1).permute(2,0,1)
                           if lpips else self.preprocess(rgb))
        return self.torch.stack(tensors).to(self.device)


def open_db(path):
    db = sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA journal_mode=DELETE')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS protocol (json TEXT NOT NULL)')
    types = {k:'INTEGER' for k in FIELDS[:9]}
    types.update(method='TEXT', image_kind='TEXT')
    db.execute('CREATE TABLE IF NOT EXISTS scores (' + ','.join(f'{k} {types.get(k,"REAL")}' for k in FIELDS)
               + ', PRIMARY KEY (method,group_id,task_index,seed,step))')
    db.execute('CREATE TABLE IF NOT EXISTS completed (method TEXT, group_id INTEGER, task_index INTEGER, seed INTEGER, '
               'metric_rows INTEGER, elapsed_seconds REAL, PRIMARY KEY(method,group_id,task_index,seed))')
    db.commit()
    return db


def contract(args, data):
    from diffusers import PNDMScheduler
    scheduler = PNDMScheduler.from_pretrained(str(args.base_model), subfolder='scheduler')
    scheduler.set_timesteps(49)
    if len(scheduler.timesteps) != 50:
        raise ValueError('Expected exactly 50 actual PNDM steps with inference argument 49')
    required = [args.data_root/'ifashion'/s for s in ('processed/new_fitb_test.npy', 'processed/test_hist_latents.npy',
                'processed/test_history_clipembs.npy', 'new_all_item_image_paths.npy', 'new_id_cate_dict.npy',
                'cnn_features_clip.npy', 'test_grd.npy')]
    required += [args.evaluator, args.personal_clip_weights,
                 args.checkpoint_root/'checkpoint-15000/unet_ema/diffusion_pytorch_model.bin',
                 args.checkpoint_root/'checkpoint-15000/fashion_encoder_ema/diffusion_pytorch_model.bin']
    # The scorer and generator are part of the frozen resume identity.
    sources = [Path(__file__), ROOT/'fashion_psp/evaluation/evaluate_fitb_offline_pools.py',
               ROOT/'DiFashion-main/DiFashion/models/difashion.py',
               ROOT/'DiFashion-main/tools/collect_ifashion_fitb_candidates.py']
    return dict(schema=1, model='difashion', task_count=len(data.tasks), total_dataset_tasks=data.total,
                groups=args.groups, methods=args.methods, bon_candidates=args.bon_candidates,
                psp_candidates=args.psp_candidates, bon_seed_base=42, psp_seed_base=2026,
                seed_mapping='base + group*1000000 + original_task_index*10000 + slot',
                actual_steps=50, scheduler_argument=49, timesteps=scheduler.timesteps.tolist(),
                step_semantics='1..49: native pre-update x_prediction; 50: terminal scheduler decode',
                metrics=dict(intermediate=['compatibility','personal'], terminal=list(METRICS)),
                generated_image_files=0, pruning=False, population='all full-pool candidates; no policy selection',
                precision='diffusion autocast fp16; metric models and scoring FP32, TF32 disabled',
                seed_batch_size=args.seed_batch_size, metric_batch_size=args.batch_size,
                decode_batch_size=args.decode_batch_size, world_size=args.world_size,
                image_root=str(args.image_root.resolve()), base_model=str(args.base_model.resolve()),
                assets=[signature(p) for p in required],
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def prepare(args):
    from collect_ifashion_fitb_candidates import task_rows
    import numpy as np
    metric_args = SimpleNamespace(model='difashion', data_root=args.data_root/'ifashion',
        image_root=args.image_root, max_tasks=args.max_tasks, device=args.device,
        personal_clip_weights=args.personal_clip_weights)
    data = Dataset(metric_args)
    tasks = task_rows(np.load(metric_args.data_root/'processed/new_fitb_test.npy', allow_pickle=True).item())[:args.max_tasks]
    for task in data.tasks:
        data.gt(task)  # Validate all GT/context IDs before consuming any GPU allocation.
    return metric_args, data, tasks, contract(args, data)


def generate(args, metric_args, data, tasks, db):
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
                        def add(step, timestep, views, kind):
                            if len(views) != n:
                                raise ValueError('Decoded image count differs from seed batch')
                            for (slot,seed), image in zip(batch,views):
                                rows.append(dict(method=method, group_id=group, task_index=task['task_index'],
                                    uid=task['uid'], oid=task['oid'], candidate_index=slot, seed=seed,
                                    step=step, terminal_step=50, scheduler_timestep=timestep, image_kind=kind))
                                images.append(image)
                                if len(rows) >= args.batch_size:
                                    flush()
                        def callback(index,timestep,before,noise,prediction,after):
                            observed.append(int(timestep))
                            if method == 'psp' and index+1 < 50:
                                views = []
                                # Decode a bounded microbatch together, then restore native
                                # slicing for the terminal pipeline decode.
                                slicing = model.vae.use_slicing
                                model.vae.disable_slicing()
                                try:
                                    for chunk in prediction.split(args.decode_batch_size):
                                        decoded = model.vae.decode(chunk/model.vae.config.scaling_factor, return_dict=False)[0]
                                        views.extend(model.image_processor.postprocess(decoded,output_type='pil',do_denormalize=[True]*len(chunk)))
                                finally:
                                    if slicing:
                                        model.vae.enable_slicing()
                                add(index+1,int(timestep),views,'native_pre_update_x_prediction')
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
                            expected = set(range(1,51)) if method == 'psp' else {50}
                            for _,seed in batch:
                                candidate = [r for r in scored if r['seed'] == seed]
                                if len(candidate) != len(expected) or {r['step'] for r in candidate} != expected:
                                    raise ValueError('Incomplete candidate scores')
                            # One durable transaction; interrupted batches are regenerated, never partially reused.
                            with db:
                                db.executemany(insert,[tuple(r[k] for k in FIELDS) for r in scored])
                                db.executemany('INSERT INTO completed VALUES (?,?,?,?,?,?)',[
                                    (method,group,task['task_index'],seed,len(expected),(time.perf_counter()-began)/n) for _,seed in batch])
                            completed.update((method,group,task['task_index'],seed) for _,seed in batch)
                            print(json.dumps(dict(rank=args.rank,task=task['task_index'],group=group,method=method,
                                seeds=[s for _,s in batch],metric_rows=len(scored),seconds=round(time.perf_counter()-began,3),
                                completed_candidates=len(completed),gpu_peak_gib=round(torch.cuda.max_memory_allocated(device)/2**30,2))),flush=True)
                            del result, initial
                        finally:
                            hook.remove()


def export(args, protocol):
    paths = [args.output_root/f'metrics_rank{rank}.sqlite' for rank in range(args.world_size)]
    expected_candidates = protocol['task_count']*len(args.groups)*sum(args.bon_candidates if m=='bon' else args.psp_candidates for m in args.methods)
    expected_rows = protocol['task_count']*len(args.groups)*sum(args.bon_candidates if m=='bon' else 50*args.psp_candidates for m in args.methods)
    destination = args.output_root/'candidate_metrics.csv'
    temp = destination.with_suffix('.csv.tmp')
    candidates = rows = 0
    with temp.open('w',newline='',encoding='utf-8-sig') as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        for rank,path in enumerate(paths):
            if not path.exists():
                continue
            with sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True) as db:
                saved = db.execute('SELECT json FROM protocol').fetchone()
                if saved is None or json.loads(saved[0]) != protocol:
                    raise ValueError(f'Protocol mismatch: {path}')
                if db.execute('SELECT COUNT(*) FROM scores WHERE task_index % ? != ?', (args.world_size,rank)).fetchone()[0]:
                    raise ValueError('Rows assigned to wrong GPU shard')
                candidates += db.execute('SELECT COUNT(*) FROM completed').fetchone()[0]
                for row in db.execute('SELECT '+','.join(FIELDS)+' FROM scores ORDER BY task_index,group_id,method,candidate_index,step'):
                    writer.writerow(row)
                    rows += 1
    os.replace(temp,destination)
    report = dict(complete=candidates==expected_candidates and rows==expected_rows, expected_candidates=expected_candidates,
        completed_candidates=candidates,expected_metric_rows=expected_rows,metric_rows=rows,generated_images_saved=0,
        table=str(destination),note='All candidate scores, not selected-policy means. Empty CS/CIS/LPIPS fields are intentional before step 50.')
    (args.output_root/'status.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if args.require_complete and not report['complete']:
        raise SystemExit(2)


def main():
    args = parse_args()
    print(f'Rank {args.rank}: validating inputs and preparing protocol',flush=True)
    metric_args, data, tasks, protocol = prepare(args)
    if args.preflight_only:
        print(json.dumps(protocol,indent=2),flush=True)
        return
    args.output_root.mkdir(parents=True,exist_ok=True)
    if args.export_only:
        export(args, protocol)
        return
    db = open_db(args.output_root/f'metrics_rank{args.rank}.sqlite')
    try:
        saved = db.execute('SELECT json FROM protocol').fetchone()
        if saved and json.loads(saved[0]) != protocol:
            raise ValueError('Resume protocol changed; use a new output directory')
        if saved is None:
            db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol,sort_keys=True),))
            db.commit()
        generate(args,metric_args,data,tasks,db)
    finally:
        db.close()


if __name__ == '__main__':
    main()
