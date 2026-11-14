"""Create a few metadata symlinks and provision official evaluation weights."""
import json
import os
from pathlib import Path

os.environ['HF_HUB_DISABLE_XET'] = '1'
import numpy as np

home = Path('/home/users/u105014')
assets = Path('/project/home/p201573/u105014')
dual = assets/'dualfashion-assets/dataset_download/ifashion'
di = assets/'difashion-assets/extracted/ifashion/ifashion'
for name in ('all_item_image_paths.npy', 'processed/fitb_test.npy'):
    a, b = [np.load(p/name,allow_pickle=True) for p in (di,dual)]
    if name.endswith('fitb_test.npy'):
        a,b=a.item(),b.item()
        assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a), 'FITB data mismatch'
    else:
        assert np.array_equal(a,b), 'Item image index mismatch'
view = home/'difashion-stream-data/ifashion'
links = {'processed/new_fitb_test.npy':'processed/fitb_test.npy',
         'processed/test_hist_latents.npy':'processed/test_hist_latents.npy',
         'processed/test_history_clipembs.npy':'processed/test_history_clipembs.npy',
         'new_all_item_image_paths.npy':'all_item_image_paths.npy',
         'new_id_cate_dict.npy':'id_cate_dict.npy',
         'cnn_features_clip.npy':'cnn_features_clip.npy', 'test_grd.npy':'test_grd.npy'}
for name,source in links.items():
    target = view/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_symlink():
        assert target.resolve()==(dual/source).resolve()
    elif target.exists():
        raise FileExistsError(target)
    else:
        target.symlink_to(dual/source)
print('Verified metadata view:', view, flush=True)
cache = home/'model-cache'
from huggingface_hub import hf_hub_download
path = hf_hub_download('laion/CLIP-ViT-H-14-laion2B-s32B-b79K','open_clip_model.safetensors',
                       local_dir=str(cache/'openclip'))
print('OpenCLIP ready:',path,flush=True)
os.environ['TORCH_HOME'] = str(cache/'torch')
import torch
state = torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/vgg16-397923af.pth',
                    model_dir=str(cache/'torch/hub/checkpoints'),check_hash=True,weights_only=True,progress=False)
del state
import lpips
model = lpips.LPIPS(net='vgg')
print('LPIPS/VGG ready',flush=True)
del model
print(json.dumps(dict(data_root=str(view.parent), images=str(dual/'semantic_category'),clip=str(path),
    torch_home=os.environ['TORCH_HOME'])),flush=True)
