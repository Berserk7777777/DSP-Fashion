"""Shape-only MAC FLOPs, including SDPA, from the frozen inference architectures.

No weights, images or GPU allocation are required. One multiply-add is 2 FLOPs.
Elementwise activations, normalization, RNG and scheduler arithmetic are excluded.
"""
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path('/home/users/u105014/DSP-Fashion')
OUT = Path('/home/users/u105014/generation-flops-20261114')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'DualFashion-main'))


def main():
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from diffusers import UNet2DConditionModel, AutoencoderKL
    from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel
    from sd3_modules.sd3_model import SD3JointModelFlexible
    from fashion_psp.benchmarks.fashiondpo_ddim import attach_lora

    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    result = dict(torch=torch.__version__, convention='1 MAC = 2 FLOPs',
                  scope='Convolution, matrix multiplication and attention QK/AV. No elementwise/norm/activation/RNG/scheduler or Personal reward.',
                  execution='meta device; original architecture; no checkpoint weights needed', components={}, configs={})

    def config(path):
        raw = path.read_bytes()
        result['configs'][str(path)] = dict(sha256=hashlib.sha256(raw).hexdigest(), config=json.loads(raw))
        return json.loads(raw)

    def save():
        (OUT / 'component_flops.json').write_text(json.dumps(result, indent=2) + '\n')

    def count(name, fn):
        start = time.time()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            fn()
        counts = counter.get_flop_counts()['Global']
        row = dict(flops=counter.get_total_flops(), operators={str(k):v for k,v in counts.items()}, seconds=time.time()-start)
        assert row['flops'] > 0
        result['components'][name] = row
        save()
        print(name, json.dumps(row), flush=True)

    def tensor(*shape, dtype=torch.float32):
        return torch.empty(shape, device='meta', dtype=dtype)

    base = Path('/project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base')
    dif = Path('/project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000/checkpoint-15000')
    dpo = Path('/project/home/p201573/u105014/fashiondpo-assets')
    dual = Path('/project/home/p201573/u105014/dualfashion-assets/checkpoint/0057501')
    for name, path in [('difashion',dif/'unet_ema/config.json'),('fashiondpo',dpo/'checkpoint_ifashion/unet/config.json')]:
        with torch.device('meta'):
            model = UNet2DConditionModel.from_config(config(path)).eval()
            if name == 'fashiondpo':
                weights = torch.load(dpo/'checkpoint_ifashion/attn/pytorch_lora_weights.bin',map_location='meta',weights_only=True)
                attach_lora(model, weights)
        count(name+'_unet_per_branch_item_step', lambda: model(tensor(1,8,64,64),tensor(1),encoder_hidden_states=tensor(1,77,1024),return_dict=False))
        del model
        gc.collect()
    for name, path in [('sd2',base/'vae/config.json'),('dual',dual/'vae/config.json')]:
        with torch.device('meta'):
            vae = AutoencoderKL.from_config(config(path)).eval()
        channels = vae.config.latent_channels
        count(name+'_vae_encode_per_image',lambda:vae.encode(tensor(1,3,512,512)))
        count(name+'_vae_decode_per_image',lambda:vae.decode(tensor(1,channels,64,64)))
        del vae
        gc.collect()
    with torch.device('meta'):
        clip = CLIPTextModel(CLIPTextConfig(**config(base/'text_encoder/config.json'))).eval()
    count('sd2_clip_text_per_sequence77',lambda:clip(input_ids=tensor(1,77,dtype=torch.long)))
    del clip
    with torch.device('meta'):
        transformer = SD3JointModelFlexible.from_config(config(dual/'transformer/config.json')).eval()
    # Four guidance branches each contain preference+sentence = 256+256 tokens.
    count('dualfashion_transformer_per_branch_item_step',lambda:transformer(hidden_states=tensor(1,16,64,64),timestep=tensor(1),encoder_hidden_states=tensor(1,512,transformer.config.joint_attention_dim),pooled_projections=None,return_dict=False))
    del transformer
    gc.collect()
    with torch.device('meta'):
        t5 = T5EncoderModel(T5Config(**config(dual/'text_encoder/config.json'))).eval()
    count('dual_t5_text_per_sequence256',lambda:t5(input_ids=tensor(1,256,dtype=torch.long)))
    del t5
    for name,path in [('difashion',dif/'fashion_encoder_ema/config.json'),('fashiondpo',dpo/'checkpoint_ifashion/fashion_encoder/config.json')]:
        c=config(path)
        dim=c['latent_channels']*c['latent_size']**2
        result['components'][name+'_mutual_per_item_step']=dict(flops=4*dim*c['hid_dim'],method='two dense layers, 2*in*out each')
    result['complete']=True
    save()
    print('COMPLETE',flush=True)


if __name__ == '__main__':
    main()
