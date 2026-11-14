"""Balance the new seed-count experiments across task shards on four GPUs."""
import hashlib
from pathlib import Path
from fashion_psp.benchmarks import benchmark_difashion_extra_bon as extra

PREPARE=extra.prepare


def partition(tasks,multipliers,rank,world_size):
    # Original main assigns every world_size-th multiplier to a rank. Repeating
    # each multiplier gives every task shard all requested seed counts once.
    return tasks[rank::world_size],[m for m in multipliers for _ in range(world_size)]


def prepare(args):
    result=list(PREPARE(args))
    contract=result[-1]
    contract['global_task_indices']=contract['task_indices']
    tasks,multipliers=partition(result[0],result[3],args.rank,args.world_size)
    if not tasks:
        raise ValueError('Empty supplementary task shard')
    result[0],result[3]=tasks,multipliers
    contract['task_indices']=[t['task_index'] for t in tasks]
    contract['tasks']=[dict(task_index=t['task_index'],uid=t['uid'],oid=t['oid']) for t in tasks]
    contract['task_partition']=dict(rank=args.rank,world_size=args.world_size,
        rule='sample position modulo world_size; every rank runs all seed counts')
    path=Path(__file__)
    contract['sources'][str(path.relative_to(extra.original.ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main():
    extra.prepare=prepare
    extra.main()


if __name__=='__main__':
    main()
