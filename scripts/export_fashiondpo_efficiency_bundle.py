"""Validate baseline and OOM retries, then archive existing numeric evidence."""
import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile


BASE = Path('/home/users/u105014/fashiondpo-stream-results')
REPO = Path('/home/users/u105014/DSP-Fashion')
KEY = ('task_type', 'task_index', 'method', 'multiplier', 'repeat')


def read_rows(root, prefix):
    rows = []
    for rank in range(4):
        path = root / (prefix + '_rank%d.jsonl' % rank)
        if path.exists():
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    return rows


def main():
    baseline = BASE / 'online-efficiency-ddim50-v1'
    retry = BASE / 'online-efficiency-ddim50-microbatch64-v1'
    for root in (baseline, retry):
        assert all((root / ('complete_rank%d.json' % i)).is_file() for i in range(4))
        for i in range(4):
            config = json.loads((root / ('config_rank%d.json' % i)).read_text())
            assert config['actual_steps'] == config['default_steps'] == 50
            assert config['scheduler'] == 'DDIMScheduler'
        command = [sys.executable, str(REPO / 'scripts/summarize_fashiondpo_efficiency.py'), str(root)]
        if root == retry:
            command.extend(['--retry-baseline', str(baseline)])
        subprocess.run(command, check=True)
    original = read_rows(baseline, 'measurements')
    retried = read_rows(retry, 'measurements')
    key = lambda r: tuple(r[k] for k in KEY)
    assert len(original) == len({key(r) for r in original}) == 1152
    assert len(retried) == len({key(r) for r in retried})
    failures = {key(r) for r in original if r['status'] != 'ok'}
    assert {key(r) for r in retried} == failures
    selected = [r for r in original if r['status'] == 'ok'] + retried
    assert len(selected) == len({key(r) for r in selected}) == 1152
    for r in selected:
        assert r['status'] == 'ok'
        items = 4 if r['task_type'] == 'gor' else 1
        assert r['logical_denoise_steps'] == 50 and r['lora_projections'] == 128
        assert r['particle_steps'] == 50 * r['multiplier']
        assert r['generated_items'] == items
        assert sum(r['active_item_batch_by_step']) == r['item_particle_steps'] == 50*r['multiplier']*items
        assert r['unet_launches'] >= 50
        assert r['unet_microbatch'] == (64 if key(r) in failures else 0)
        for field in ('runtime_s', 'peak_allocated_gib', 'peak_reserved_gib'):
            assert math.isfinite(r[field]) and r[field] > 0
    warm = read_rows(baseline, 'warmup')
    retry_warm = read_rows(retry, 'warmup')
    report = dict(
        time=datetime.datetime.now().astimezone().isoformat(),
        baseline_records=len(original), baseline_successful=sum(r['status']=='ok' for r in original),
        baseline_skipped_after_config_oom=sum(r['status']=='skipped_after_config_oom' for r in original),
        baseline_measured_oom=sum(r['status']=='oom' for r in original),
        baseline_warmup_oom=sum(r['status']=='oom' for r in warm),
        retry_records=len(retried), retry_successful=sum(r['status']=='ok' for r in retried),
        retry_warmup_oom=sum(r['status']=='oom' for r in retry_warm),
        successful_unique_keys=len(selected), validated=True,
        failed_configurations=sorted({(r['task_type'],r['method'],r['multiplier']) for r in original if r['status']!='ok'}),
        results_are_separate=True, allocation_release_requested=False)
    validation = BASE / 'efficiency_export_validation_20261113.json'
    validation.write_text(json.dumps(report, indent=2)+'\n')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    archive = BASE / ('fashiondpo_efficiency_'+stamp+'.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(validation, validation.name)
        for name in ('online-efficiency-ddim50-v1', 'online-efficiency-ddim50-microbatch64-v1',
                     'online-efficiency-ddim50-smoke-v2', 'online-efficiency-control-v2'):
            for p in sorted((BASE/name).rglob('*')):
                if p.is_file():
                    z.write(p, str(p.relative_to(BASE)))
    report.update(archive=str(archive), bytes=archive.stat().st_size,
                  sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (BASE/'efficiency_export_archive_20261113.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
