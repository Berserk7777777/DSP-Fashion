"""Extract only the15 expected checkpoint files, checking CRC and local SHA256."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import zipfile


def main():
    base=Path('/project/home/p201573/u105014/dualfashion-assets')
    model=base/'checkpoint/0057501'
    archive=base/'checkpoint.zip'
    manifest=json.loads((model/'transfer_manifest.json').read_text(encoding='utf-8-sig'))
    expected={'checkpoint/0057501/'+r['path']:r for r in manifest['files']}
    verified=[]
    with zipfile.ZipFile(archive) as z:
        entries={i.filename:i for i in z.infolist() if not i.is_dir()}
        if len(entries)!=len([i for i in z.infolist() if not i.is_dir()]) or set(entries)!=set(expected):
            raise ValueError('Archive file inventory differs from local checkpoint manifest')
        for name,row in expected.items():
            if entries[name].file_size!=row['bytes']:
                raise ValueError('Wrong uncompressed size: '+name)
            target=(base/name).resolve()
            if base.resolve() not in target.parents:
                raise ValueError('Unsafe archive path')
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_name(target.name+'.extract.tmp')
            h=hashlib.sha256()
            total=0
            with z.open(name) as source,temp.open('wb') as destination:
                for chunk in iter(lambda:source.read(8*1024*1024),b''):
                    destination.write(chunk)
                    h.update(chunk)
                    total+=len(chunk)
                destination.flush()
                os.fsync(destination.fileno())
            if total!=row['bytes'] or h.hexdigest()!=row['sha256']:
                raise ValueError('Transferred checkpoint SHA256 mismatch: '+name)
            os.replace(temp,target)
            verified.append(name)
            print('Verified CRC/SHA256 and extracted '+name,flush=True)
    report=dict(time=datetime.datetime.now().astimezone().isoformat(),archive=str(archive),
        archive_bytes=archive.stat().st_size,verified_files=len(verified),uncompressed_bytes=sum(r['bytes'] for r in manifest['files']),
        all_file_sha256_match_local=True,archive_preserved=True)
    (base/'checkpoint_extraction_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
