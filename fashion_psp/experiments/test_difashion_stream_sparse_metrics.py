"""Mixed-plan export, required-step integrity and atomic provenance tests."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from fashion_psp.experiments.run_difashion_stream_metrics import FIELDS, ROOT, open_db
from fashion_psp.experiments.stream_metric_schedule import FULL, SPARSE, register_plan, required_steps
from scripts.export_difashion_stream_table import export


class SparseResumeTests(unittest.TestCase):
    def populate(self, root):
        db = open_db(root/'metrics_rank0.sqlite')
        protocol = dict(task_count=1, groups=[0], methods=['psp'], psp_candidates=32,
                        world_size=1, source_sha256={})
        db.execute('INSERT INTO protocol VALUES (?)', (json.dumps(protocol),))
        db.commit()
        plan_id = register_plan(db, ROOT)
        with db:
            for slot in range(32):
                # Slot 17 was completed before switching and must keep all 50 rows.
                policy = FULL if slot <= 16 else SPARSE
                steps = required_steps('psp', slot, policy)
                for step in steps:
                    row = dict(method='psp',group_id=0,task_index=0,uid=1,oid=2,
                               candidate_index=slot,seed=2026+slot,step=step,
                               scheduler_timestep=50-step,image_kind='test',
                               compatibility=.5,personal=float(step),cs=None,cis=None,lpips=None)
                    if step == 50:
                        row.update(cs=20.,cis=30.,lpips=.2)
                    db.execute('INSERT INTO scores VALUES ('+','.join('?' for _ in FIELDS)+')',
                               tuple(row[k] for k in FIELDS))
                db.execute('INSERT INTO completed VALUES (?,?,?,?,?,?)',
                           ('psp',0,0,2026+slot,len(steps),1.))
                if policy == SPARSE:
                    db.execute('INSERT INTO candidate_plans VALUES (?,?,?,?,?)',
                               ('psp',0,0,2026+slot,plan_id))
        return db

    def test_mixed_preserved_and_sparse_candidates_export_without_data_loss(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.populate(root).close()
            report = export(root, True)
            self.assertEqual(report['metric_rows'], 902)
            self.assertEqual(report['evaluation_policy_counts'], {FULL:17, SPARSE:15})
            with (root/'candidate_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),32)
            self.assertEqual(rows[16]['personal_s01'],'1.0')
            self.assertEqual(rows[17]['personal_s01'],'')
            self.assertEqual(rows[23]['personal_s37'],'37.0')
            self.assertEqual(rows[24]['personal_s37'],'')
            self.assertTrue(all(r['cs']=='20.0' and r['personal_s50']=='50.0' for r in rows))

    def test_missing_requested_step_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db = self.populate(root)
            with db:
                db.execute('DELETE FROM scores WHERE candidate_index=24 AND step=24')
            db.close()
            with self.assertRaisesRegex(ValueError,'Incomplete/uncommitted'):
                export(root, True)

    def test_plan_and_completion_rollback_together(self):
        with tempfile.TemporaryDirectory() as d:
            db = open_db(Path(d)/'metrics_rank0.sqlite')
            plan_id = register_plan(db, ROOT)
            with self.assertRaises(RuntimeError):
                with db:
                    db.execute('INSERT INTO completed VALUES (?,?,?,?,?,?)',('psp',0,0,2042,4,1.))
                    db.execute('INSERT INTO candidate_plans VALUES (?,?,?,?,?)',('psp',0,0,2042,plan_id))
                    raise RuntimeError('interrupted')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM completed').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM candidate_plans').fetchone()[0],0)
            db.close()

    def test_source_plan_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db = self.populate(root)
            with db:
                db.execute("UPDATE collection_plans SET json='{}'")
            db.close()
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                export(root, True)


if __name__ == '__main__':
    unittest.main()
