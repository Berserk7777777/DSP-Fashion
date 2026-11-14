"""Read-only streamed SHA256 verification before loading transferred weights."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path('/project/home/p201573/u105014/dualfashion-assets/checkpoint/0057501')
    manifest=json.loads((root/'transfer_manifest.json').read_text())
    for row in manifest['files']:
        path=root/row['path']
        if path.stat().st_size!=row['bytes']:
            raise ValueError('Incomplete checkpoint: '+str(path))
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):
                h.update(chunk)
        if h.hexdigest()!=row['sha256']:
            raise ValueError('Checkpoint transfer hash mismatch: '+str(path))
        print('Verified '+row['path'],flush=True)
    print('PASS complete checkpoint SHA256 transfer verification',flush=True)


if __name__=='__main__':
    main()
