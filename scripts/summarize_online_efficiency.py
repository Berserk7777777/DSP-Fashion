"""Summarize measured online inference without treating OOM as zero runtime."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def summarize(root,expected_ranks=4):
    if expected_ranks<1:
        raise ValueError('Expected ranks must be positive')
    rows=[]
    warm=[]
    for p in sorted(root.glob('measurements_rank*.jsonl')):
        rows.extend(json.loads(x) for x in p.read_text().splitlines() if x)
    for p in sorted(root.glob('warmup_rank*.jsonl')):
        warm.extend(json.loads(x) for x in p.read_text().splitlines() if x)
    groups={}
    for row in rows:
        groups.setdefault((row['task_type'],row['multiplier'],row['method']),[]).append(row)
    summaries=[]
    numeric=('runtime_s','generation_s','unet_cuda_s','decode_s','reward_s','prune_s','peak_allocated_gib','peak_reserved_gib')
    for (task_type,multiplier,method),group in sorted(groups.items()):
        success=[r for r in group if r['status']=='ok']
        result=dict(task_type=task_type,multiplier=multiplier,method=method,records=len(group),successful=len(success),
                    tasks=len({r['task_index'] for r in success}),
                    oom=sum(r['status']=='oom' for r in group+warm if r.get('task_type')==task_type and r.get('multiplier')==multiplier and r.get('method')==method),
                    skipped=sum(r['status'].startswith('skipped') for r in group))
        for field in numeric:
            values=[r[field] for r in success]
            result[field+'_mean']=statistics.mean(values) if values else None
            result[field+'_std']=statistics.stdev(values) if len(values)>1 else None
            result[field+'_max']=max(values) if values else None
        summaries.append(result)
    root.mkdir(parents=True,exist_ok=True)
    for filename,data in (('summary.csv',summaries),('per_task.csv',[{k:v for k,v in row.items() if k not in ('trace','active_item_batch_by_step')} for row in rows])):
        fields=list(dict.fromkeys(k for row in data for k in row)) or ['status']
        with (root/filename).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    report=dict(measurement_records=len(rows),summaries=summaries,
                completed_ranks=[p.name for p in sorted(root.glob('complete_rank*.json'))],
                expected_ranks=expected_ranks,
                all_ranks_finished=all((root/('complete_rank%d.json'%rank)).is_file() for rank in range(expected_ranks)),
                generated_images_saved=0,allocation_release_requested=False)
    (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--expected-ranks',type=int,default=4)
    args=p.parse_args()
    summarize(args.root,args.expected_ranks)
