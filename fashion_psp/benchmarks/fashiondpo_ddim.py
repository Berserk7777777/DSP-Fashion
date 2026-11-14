"""FashionDPO published LoRA on its inherited DiFashion model, with online DDIM.

The public FashionDPO repository omits models/difashion.py. This adapter uses
the inherited DiFashion architecture and audits its uninterrupted DDIM output.
No upstream source or existing experiment is modified.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


class ActiveLoRALinear(nn.Module):
    """Unmerged old diffusers LoRA: base(x) + up(down(x)), scale=1."""
    def __init__(self, base, down, up):
        super().__init__()
        if down.ndim != 2 or up.shape != (base.out_features, down.shape[0]) or down.shape[1] != base.in_features:
            raise ValueError('LoRA shape mismatch')
        self.base = base
        self.down = nn.Linear(down.shape[1], down.shape[0], bias=False)
        self.up = nn.Linear(up.shape[1], up.shape[0], bias=False)
        with torch.no_grad():
            self.down.weight.copy_(down)
            self.up.weight.copy_(up)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, value, *args, **kwargs):
        return self.base(value) + self.up(self.down(value))


class CategoryHistory(dict):
    """Normalize scalar tensor category keys for the inherited model lookup."""
    def __contains__(self, key):
        return super().__contains__(int(key))

    def __getitem__(self, key):
        return super().__getitem__(int(key))


def attach_lora(unet, weights):
    consumed = set()
    count = 0
    for key in sorted(weights):
        if not key.endswith('.down.weight'):
            continue
        prefix = key[:-len('.down.weight')]
        up_key = prefix + '.up.weight'
        attention_path, projection = prefix.split('.processor.')
        projection = {'to_q_lora':'to_q', 'to_k_lora':'to_k', 'to_v_lora':'to_v', 'to_out_lora':'to_out.0'}[projection]
        path = attention_path + '.' + projection
        parent_path, name = path.rsplit('.', 1)
        parent = unet.get_submodule(parent_path)
        base = parent[int(name)] if name.isdigit() else getattr(parent, name)
        layer = ActiveLoRALinear(base, weights[key], weights[up_key])
        if name.isdigit():
            parent[int(name)] = layer
        else:
            setattr(parent, name, layer)
        consumed.update((key, up_key))
        count += 1
    if consumed != set(weights) or count != 128:
        raise ValueError('Expected all 256 published LoRA tensors in 128 active projections')
    return count


def load_tensor_file(path):
    return torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)


class Engine:
    def __init__(self, args, history, personal):
        import logging
        import numpy as np
        import open_clip
        from diffusers import DDIMScheduler, UNet2DConditionModel
        from diffusers.models.attention_processor import AttnProcessor2_0
        from safetensors.torch import load_file
        from torchvision import transforms
        from collect_ifashion_fitb_candidates import DiFashion, MutualEncoder, data_utils, make_model_args
        self.args, self.personal = args, personal
        self.history = {uid:CategoryHistory({int(k):v for k,v in mapping.items()}) for uid,mapping in history.items()}
        self.device = torch.device('cuda:0')
        ids = np.load(args.data_root/'ifashion/new_id_cate_dict.npy', allow_pickle=True).item()
        self.model = DiFashion(make_model_args(args), logging.getLogger('fashiondpo'), len(ids), self.device)
        lora = load_tensor_file(args.model_path/'checkpoint_ifashion/attn/pytorch_lora_weights.bin')
        self.model.unet, loading = UNet2DConditionModel.from_pretrained(str(args.model_path/'checkpoint_ifashion/unet'), output_loading_info=True)
        if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs') or set(loading.get('unexpected_keys',[]))-set(lora):
            raise ValueError('Unconsumed FashionDPO U-Net parameters: '+str(loading))
        self.model.unet.set_attn_processor(AttnProcessor2_0())
        self.lora_projections = attach_lora(self.model.unet, lora)
        print('PASS U-Net loader: no missing/mismatched base parameters; '+str(len(loading.get('unexpected_keys',[])))+' legacy LoRA keys covered by the published adapter',flush=True)
        config = json.loads((args.model_path/'checkpoint_ifashion/fashion_encoder/config.json').read_text())
        self.model.fashion_encoder = MutualEncoder.from_config(config)
        self.model.fashion_encoder.load_state_dict(load_tensor_file(args.model_path/'diffusion_pytorch_model.bin'), strict=True)
        self.model.noise_scheduler = DDIMScheduler.from_pretrained(str(args.base_model), subfolder='scheduler')
        self.model.to(self.device).eval().requires_grad_(False)
        self.model.vae.enable_slicing()
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms('ViT-H-14', pretrained=None)
        clip_weights = load_file(str(args.personal_clip_weights), device='cpu')
        self.clip.load_state_dict(clip_weights, strict=True)
        self.clip = self.clip.to(self.device).float().eval().requires_grad_(False)
        if not torch.equal(self.clip.visual.conv1.weight.detach().cpu(), clip_weights['visual.conv1.weight'].float()):
            raise ValueError('FP32 Personal weight audit failed')
        del clip_weights, lora
        paths = np.load(args.data_root/'ifashion/new_all_item_image_paths.npy', allow_pickle=True)
        self.dataset = data_utils.ImagePathDataset(str(args.image_root), paths, transforms.Compose([
            transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(512), transforms.ToTensor()]), do_normalize=True)
        self.events, self.batches = [], []
        self.physical_forwards = 0
        original_forward = self.model.unet.forward
        def forward(sample, timestep, encoder_hidden_states, return_dict=False):
            size = args.unet_microbatch or len(sample)
            self.batches.append(len(sample)//4)
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
            outputs = []
            for start in range(0, len(sample), size):
                self.physical_forwards += 1
                outputs.append(original_forward(sample[start:start+size], timestep,
                    encoder_hidden_states=encoder_hidden_states[start:start+size], return_dict=False)[0])
            result = torch.cat(outputs) if len(outputs)>1 else outputs[0]
            last.record()
            self.events.append((first,last))
            return (result,)
        self.model.unet.forward = forward
        print('PASS all 256 LoRA tensors loaded into 128 active, unmerged projections; direct FP32 Personal audit', flush=True)

    def score(self, task, latents, task_type):
        from fashion_psp.benchmarks.benchmark_difashion_online_efficiency import Engine as SharedEngine
        return SharedEngine.score(self, task, latents, task_type)

    def inputs(self, task, kind, initial):
        outfit = torch.zeros(4, dtype=torch.long, device=self.device) if kind=='gor' else torch.as_tensor(task['outfit'], device=self.device)
        pixels = torch.stack([self.dataset[int(i)] for i in outfit]).to(self.device)
        with torch.autocast('cuda', dtype=torch.float16):
            context = self.model.vae.encode(pixels).latent_dist.mode()*self.model.vae.config.scaling_factor
        positions = list(range(4)) if kind=='gor' else [list(task['outfit']).index(0)]
        null = context[positions[0]]
        alive = [self.args.seed_base+task['task_index']*10000+i for i in range(initial)]
        items = len(positions)
        latents = torch.cat([torch.randn((items,4,64,64), device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(seed), dtype=self.model.text_encoder.dtype)
            for seed in alive])*self.model.noise_scheduler.init_noise_sigma
        tokens = torch.as_tensor(task['input_ids'],device=self.device)[positions].repeat(initial,1)
        with torch.autocast('cuda',dtype=torch.float16):
            prompts = self.model.text_encoder(tokens)[0]
            null_ids = self.model.tokenizer([''], padding='max_length', max_length=prompts.shape[1], truncation=True, return_tensors='pt').input_ids.to(self.device)
            null_prompt = self.model.text_encoder(null_ids)[0].repeat(len(prompts),1,1)
        # Match the inherited model's dtype for concatenated conditioning.
        prompts = prompts.to(self.model.text_encoder.dtype)
        user = self.history[task['uid']]
        hist = torch.stack([user[int(task['category'][p])] if int(task['category'][p]) in user else null for p in positions]).to(self.device).repeat(initial,1,1,1)
        return outfit, context, null, positions, alive, latents, prompts, null_prompt, hist

    def run(self, task, kind, method, multiplier, audit=False):
        from fashion_psp.benchmarks.benchmark_fashiondpo_online_efficiency import policy, particle_steps
        initial, nodes = policy(method,multiplier)
        self.events, self.batches, self.physical_forwards = [], [], 0
        torch.cuda.synchronize()
        began = time.perf_counter()
        outfit,context,null,positions,alive,latents,prompts,null_prompt,hist = self.inputs(task,kind,initial)
        original_initial = latents.clone() if audit else None
        items = len(positions)
        self.model.noise_scheduler.set_timesteps(50,device=self.device)
        if len(self.model.noise_scheduler.timesteps)!=50:
            raise ValueError('Default DDIM must have exactly 50 steps')
        generation_s=decode_s=reward_s=prune_s=0.
        trace=[]
        for step,t in enumerate(self.model.noise_scheduler.timesteps,start=1):
            n=len(alive)
            torch.cuda.synchronize()
            started=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.float16):
                all_context = context.unsqueeze(0).repeat(n,1,1,1,1)
                previous = latents.to(null.dtype).reshape(n,items,4,64,64)
                all_context[:,positions] = previous
                # The inherited model accumulates weighted slots in canonical order.
                mutual=[]
                for p in positions:
                    weighted=sum((0. if slot==p else 1.)*all_context[:,slot] for slot in range(4))
                    mutual.append(weighted)
                mutual=torch.stack(mutual,dim=1).reshape(n*items,4,64,64)
                mutual=self.model.fashion_encoder(mutual)
                nulls=null.unsqueeze(0).repeat(n*items,1,1,1)
                mutual=torch.cat([mutual,mutual,nulls,nulls])
                hist_input=torch.cat([hist,nulls,nulls,nulls])
                prompt_input=torch.cat([prompts,prompts,prompts,null_prompt]).to(self.model.text_encoder.dtype)
                scaled=self.model.noise_scheduler.scale_model_input(torch.cat([latents]*4),t)
                scaled=(1-self.model.args.eta)*scaled+self.model.args.eta*mutual
                model_input=torch.cat([scaled,hist_input],dim=1)
                allcond,cate_mutual,cate,uncond=self.model.unet(model_input,t,encoder_hidden_states=prompt_input,return_dict=False)[0].chunk(4)
                noise=uncond+4.*(allcond-cate_mutual)+5.*(cate_mutual-cate)+12.*(cate-uncond)
                prediction=self.model.pred_ori_sample_given_epsilon(t,latents,noise) if step in dict(nodes) and step<50 else None
                latents=self.model.noise_scheduler.step(noise,t,latents,eta=0.,return_dict=False)[0]
            del model_input,scaled,mutual,hist_input,prompt_input,allcond,cate_mutual,cate,uncond,noise,nulls,all_context,previous
            torch.cuda.synchronize()
            generation_s+=time.perf_counter()-started
            if step not in dict(nodes):
                continue
            scores,ds,rs=self.score(task,latents if step==50 else prediction,kind)
            del prediction
            decode_s+=ds;reward_s+=rs
            if len(scores)!=n or not all(math.isfinite(s) for s in scores):
                raise ValueError('Nonfinite/incomplete Personal scores')
            started=time.perf_counter()
            keep=dict(nodes)[step]
            indices=sorted(sorted(range(n),key=lambda i:(-scores[i],alive[i]))[:keep],key=lambda i:alive[i])
            trace.append(dict(step=step,seeds_before=alive,scores=scores,seeds_after=[alive[i] for i in indices]))
            if step<50:
                flat=torch.as_tensor([i*items+j for i in indices for j in range(items)],device=self.device)
                latents=latents.index_select(0,flat)
                prompts=prompts.index_select(0,flat)
                null_prompt=null_prompt.index_select(0,flat)
                hist=hist.index_select(0,flat)
            alive=[alive[i] for i in indices]
            torch.cuda.synchronize();prune_s+=time.perf_counter()-started
        torch.cuda.synchronize();runtime=time.perf_counter()-began
        budget=sum(self.batches)
        if len(self.batches)!=50 or budget!=multiplier*50*items:
            raise ValueError('Actual particle budget mismatch')
        expected=sum(math.ceil(4*n/self.args.unet_microbatch) if self.args.unet_microbatch else 1 for n in self.batches)
        if self.physical_forwards!=expected:
            raise ValueError('Physical U-Net launch count mismatch')
        result=dict(runtime_s=runtime,generation_s=generation_s,decode_s=decode_s,reward_s=reward_s,prune_s=prune_s,
            unet_cuda_s=sum(a.elapsed_time(b) for a,b in self.events)/1000,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            initial_seeds=initial,particle_steps=particle_steps(initial,nodes),item_particle_steps=budget,generated_items=items,
            logical_denoise_steps=50,unet_launches=self.physical_forwards,transformer_launches=self.physical_forwards,
            active_item_batch_by_step=list(self.batches),selected_seed=alive[0],
            selected_personal=trace[-1]['scores'][trace[-1]['seeds_before'].index(alive[0])],trace=trace,
            unet_microbatch=self.args.unet_microbatch,lora_projections=self.lora_projections)
        if audit:
            if method!='bon' or self.args.unet_microbatch:
                raise ValueError('Reference audit requires unchunked BoN')
            candidate_latents=latents.detach().clone()
            with torch.autocast('cuda',dtype=torch.float16):
                reference=self.model.fashion_generation(
                    uids=torch.full((initial,),task['uid'],device=self.device),oids=torch.full((initial,),task['oid'],device=self.device),
                    input_ids=torch.as_tensor(task['input_ids'],device=self.device).unsqueeze(0).repeat(initial,1,1),
                    olists=outfit.unsqueeze(0).repeat(initial,1),category=torch.as_tensor(task['category'],device=self.device).unsqueeze(0).repeat(initial,1),
                    history=self.history,num_inference_steps=50,category_guidance_scale=12.,hist_guidance_scale=4.,mutual_guidance_scale=5.,
                    outfit_latents=context.repeat(initial,1,1,1),null_latent=null,init_latents=original_initial,output_type='latent',return_dict=True)[0].images
            relative=float((candidate_latents.float()-reference.float()).norm()/reference.float().norm())
            cosine=float(torch.nn.functional.cosine_similarity(candidate_latents.float().flatten(),reference.float().flatten(),dim=0))
            if relative>.01 or cosine<.9999 or not math.isfinite(relative):
                raise ValueError('Inherited uninterrupted DDIM audit failed: '+str((relative,cosine)))
            result['reference_relative_l2']=relative;result['reference_cosine']=cosine
            print('PASS inherited uninterrupted DDIM '+kind+' relative_l2='+str(relative)+' cosine='+str(cosine),flush=True)
        return result
