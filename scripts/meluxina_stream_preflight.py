"""Small CPU allocation audit; do not import diffusion or allocate a GPU."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path('/project/home/p201573/u105014')
di = ROOT / 'difashion-assets/extracted/ifashion/ifashion'
dual = ROOT / 'dualfashion-assets/dataset_download/ifashion'
report = {'datasets': {}, 'packages': {}, 'environment': dict(job=os.getenv('SLURM_JOB_ID'))}
for package in ('torch', 'torchvision', 'diffusers', 'transformers', 'open_clip_torch', 'lpips', 'safetensors'):
    try:
        report['packages'][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        report['packages'][package] = None
for label, root in [('di', di), ('dual', dual)]:
    paths = np.load(root / 'all_item_image_paths.npy', allow_pickle=True)
    fitb = np.load(root / 'processed/fitb_test.npy', allow_pickle=True).item()
    report['datasets'][label] = dict(paths_shape=paths.shape, path_examples=paths[:5].tolist(),
        fitb_keys=list(fitb), shapes={k:np.shape(v) for k,v in fitb.items()},
        examples={k: np.asarray(v)[:1].tolist() for k,v in fitb.items()})
a = np.load(di / 'all_item_image_paths.npy', allow_pickle=True)
b = np.load(dual / 'all_item_image_paths.npy', allow_pickle=True)
report['item_paths_equal'] = bool(np.array_equal(a,b))
a = np.load(di / 'processed/fitb_test.npy', allow_pickle=True).item()
b = np.load(dual / 'processed/fitb_test.npy', allow_pickle=True).item()
report['fitb_equal'] = {k:bool(np.array_equal(a[k],b[k])) for k in a if k in b}
for name in ('id_cate_dict.npy', 'test_grd.npy', 'test_grd_dict.npy'):
    p = dual / name
    obj = np.load(p,allow_pickle=True).item()
    report[name] = dict(type=type(obj).__name__, keys=list(obj)[:8], example=repr(next(iter(obj.items())))[:1200])
features = np.load(dual / 'cnn_features_clip.npy', mmap_mode='r')
report['feature_shape'] = features.shape
image_root = dual / 'semantic_category'
missing = []
for i, rel in enumerate(np.load(dual / 'all_item_image_paths.npy', allow_pickle=True)):
    if not (image_root / str(rel)).is_file():
        missing.append([i,str(rel)])
report['missing_images_count'] = len(missing)
report['missing_images_examples'] = missing[:12]
print(json.dumps(report, indent=2, default=str), flush=True)
