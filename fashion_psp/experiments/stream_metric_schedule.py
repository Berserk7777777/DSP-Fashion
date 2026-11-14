"""Explicit per-candidate evaluation plans for preserved and sparse trajectories."""
import hashlib
import json
from pathlib import Path

FULL = 'full50'
SPARSE = 'prefix16_sparse_tail_v1'
PLAN_TABLES = '''
CREATE TABLE IF NOT EXISTS collection_plans (plan_id TEXT PRIMARY KEY, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidate_plans (
    method TEXT, group_id INTEGER, task_index INTEGER, seed INTEGER, plan_id TEXT NOT NULL,
    PRIMARY KEY(method,group_id,task_index,seed));
'''


def required_steps(method, slot, policy=FULL):
    if method not in ('bon', 'psp') or slot < 0:
        raise ValueError('Invalid method/candidate slot')
    if policy not in (FULL, SPARSE):
        raise ValueError(f'Unknown evaluation policy: {policy}')
    if method == 'bon':
        return (50,)
    if policy == FULL or slot < 16:
        return tuple(range(1, 51))
    if slot < 24:
        return (13, 24, 37, 50)
    return (13, 24, 50)


def collection_plan(root):
    root = Path(root)
    sources = ('fashion_psp/experiments/run_difashion_stream_sparse_metrics.py',
               'fashion_psp/experiments/stream_metric_schedule.py',
               'scripts/export_difashion_stream_table.py')
    return dict(policy=SPARSE, seed_slots='one-based in description; candidate_index is zero-based',
                psp_steps={'1-16': list(range(1, 51)), '17-24': [13, 24, 37, 50],
                           '25-32': [13, 24, 50]},
                terminal_metrics=['cs', 'cis', 'lpips', 'compatibility', 'personal'],
                intermediate_metrics=['compatibility', 'personal'],
                legacy_candidates='Keep all original full-step records, without regeneration or deletion',
                source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                               for name in sources})


def register_plan(db, root):
    """Extend the ledger without changing its frozen generation protocol or scores."""
    plan = collection_plan(root)
    encoded = json.dumps(plan, sort_keys=True)
    plan_id = hashlib.sha256(encoded.encode()).hexdigest()
    db.executescript(PLAN_TABLES)
    previous = db.execute('SELECT plan_id,json FROM collection_plans').fetchall()
    if previous and previous != [(plan_id, encoded)]:
        raise ValueError('Sparse evaluation source/plan changed since resume')
    with db:
        db.execute('INSERT OR IGNORE INTO collection_plans VALUES (?,?)', (plan_id, encoded))
    return plan_id


def read_plans(db, root):
    """Missing plan tables mean the original, full-step collector."""
    names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'collection_plans', 'candidate_plans'} <= names:
        if {'collection_plans', 'candidate_plans'} & names:
            raise ValueError('Incomplete collection plan schema')
        return {}, {}
    policies = {}
    for plan_id, encoded in db.execute('SELECT plan_id,json FROM collection_plans'):
        if hashlib.sha256(encoded.encode()).hexdigest() != plan_id:
            raise ValueError('Collection plan identity mismatch')
        plan = json.loads(encoded)
        if plan != collection_plan(root):
            raise ValueError('Unrecognized/modified collection plan')
        policies[plan_id] = plan['policy']
    candidates = {tuple(r[:4]): r[4] for r in db.execute('SELECT * FROM candidate_plans')}
    if any(plan_id not in policies for plan_id in candidates.values()):
        raise ValueError('Candidate references an unknown plan')
    return policies, candidates
