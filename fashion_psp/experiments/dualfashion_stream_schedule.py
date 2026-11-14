"""Frozen strict28 full-pool collection contract (one-based seed descriptions)."""
TERMINAL = 28
NODES = (7, 14, 21, 28)
POLICY = 'dual28_prefix16_sparse_tail_v1'


def required_steps(method, slot):
    if method not in ('bon', 'psp') or not 0 <= slot < (16 if method == 'bon' else 32):
        raise ValueError('Invalid method/zero-based candidate slot')
    if method == 'bon':
        return (28,)
    if slot < 16:
        return tuple(range(1, 29))
    if slot < 24:
        return NODES
    return (7, 14, 28)


def seeds(task, group, method, slots):
    if group not in (0, 1, 2):
        raise ValueError('Expected group 0/1/2')
    return [(42 if method == 'bon' else 2026) + group * 1000000 + task * 10000 + slot for slot in slots]
