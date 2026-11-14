"""Exact 28-step budgets for the online DualFashion efficiency experiment."""


def policy(method, multiplier):
    if method == 'bon' and multiplier in (2, 3, 4, 6, 8, 12, 16, 24):
        return multiplier, ((28, 1),)
    if multiplier not in (2, 4, 8, 16):
        raise ValueError('Pruned methods require multiplier 2/4/8/16')
    if method == 'psp':
        return multiplier * 2, ((7, multiplier), (14, multiplier // 2), (28, 1))
    if method == 'dsp':
        return multiplier * 3 // 2, ((7, multiplier), (21, multiplier // 2), (28, 1))
    raise ValueError(method)


def particle_steps(initial, nodes):
    previous, total, active = 0, 0, initial
    for step, keep in nodes:
        if not previous < step <= 28 or not 1 <= keep <= active:
            raise ValueError('Invalid pruning schedule')
        total += (step - previous) * active
        previous, active = step, keep
    if previous != 28 or active != 1:
        raise ValueError('Terminal selection required')
    return total


def configurations():
    return [(method, m) for m in (2, 4, 8, 16) for method in ('bon', 'psp', 'dsp')] + [
        ('bon', n) for n in (3, 6, 12, 24)]


def task_shard(indices, rank, world_size=4):
    return [task for position, task in enumerate(indices) if position % world_size == rank]
