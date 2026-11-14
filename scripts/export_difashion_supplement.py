"""Export completed supplementary measurements without generated assets."""
import contextlib
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

REPO = Path('/home/users/u105014/DSP-Fashion')
BASE = Path('/home/users/u105014/difashion-stream-results')


def main():
    sys.path.insert(0, str(REPO))
    from scripts.summarize_online_efficiency import summarize
    roots = [(BASE/'online-efficiency-bon-extra-v1', 4, 288),
             (BASE/'online-efficiency-bon24-gor-expandable-v1', 4, 36)]
    roots += [(p, 1, None) for p in sorted((BASE/'online-efficiency-oom-probes-v1').iterdir())
              if p.is_dir() and (p/'complete_rank0.json').exists()]
    manifest = dict(exported_at=datetime.datetime.now().astimezone().isoformat(),
                    generated_images_saved=0, allocation_release_requested=False, datasets=[])
    files = []
    for root, expected, count in roots:
        assert all((root/('complete_rank%d.json'%r)).exists() for r in range(expected)), str(root)
        with contextlib.redirect_stdout(io.StringIO()):
            summarize(root, expected)
        report = json.loads((root/'summary.json').read_text())
        assert report['all_ranks_finished']
        if count is not None:
            assert report['measurement_records'] == count
        for summary in report['summaries']:
            if summary['successful']:
                assert math.isfinite(summary['runtime_s_mean']) and summary['runtime_s_mean'] > 0
        manifest['datasets'].append(dict(name=root.name, path=str(root), **report))
        files += [(p, root.name+'/'+p.name) for p in sorted(root.iterdir())
                  if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv')]
    output = BASE/'exports'
    output.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    archive = output/('difashion_supplement_'+stamp+'.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, name)
        z.writestr('export_manifest.json', json.dumps(manifest, indent=2)+'\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps(dict(archive=str(archive), files=len(files)+1, bytes=archive.stat().st_size,
                         sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                         records=[(d['name'],d['measurement_records']) for d in manifest['datasets']]), indent=2))


if __name__ == '__main__':
    main()
