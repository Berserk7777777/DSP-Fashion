"""Storage failure/restart and native in-memory scorer contracts."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest

from fashion_psp.experiments.run_difashion_stream_metrics import open_db, export, FIELDS


class StorageTests(unittest.TestCase):
    def test_wide_table_keeps_all_steps_and_only_terminal_diagnostics(self):
        from scripts.export_difashion_stream_table import export as wide_export
        with tempfile.TemporaryDirectory() as d:
            protocol = dict(task_count=1,groups=[0],methods=['bon','psp'],bon_candidates=1,
                            psp_candidates=1,world_size=1,source_sha256={})
            db = open_db(Path(d)/'metrics_rank0.sqlite')
            db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol),))
            for method,seed in [('bon',42),('psp',2026)]:
                steps = range(1,51) if method=='psp' else [50]
                for step in steps:
                    row = dict(method=method,group_id=0,task_index=0,uid=1,oid=2,candidate_index=0,
                               seed=seed,step=step,scheduler_timestep=50-step,image_kind='test',
                               compatibility=.5,personal=40.+step,cs=None,cis=None,lpips=None)
                    if step==50:
                        row.update(cs=20.,cis=30.,lpips=.2)
                    db.execute('INSERT INTO scores VALUES ('+','.join('?' for _ in FIELDS)+')',tuple(row[k] for k in FIELDS))
                db.execute('INSERT INTO completed VALUES (?,?,?,?,?,?)',(method,0,0,seed,len(steps),1.))
            db.commit()
            db.close()
            report = wide_export(d,True)
            self.assertTrue(report['complete'])
            self.assertEqual((report['metric_rows'],report['table_rows']),(51,2))
            with (Path(d)/'candidate_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]['personal_s01'],'')
            self.assertEqual(float(rows[1]['personal_s01']),41.)
            self.assertEqual(float(rows[1]['personal_s50']),90.)
            self.assertEqual(float(rows[1]['cs']),20.)

    def test_interrupted_transaction_cannot_look_complete(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'metrics_rank0.sqlite'
            db = open_db(path)
            db.execute('INSERT INTO protocol VALUES (?)', ('{}',))
            db.commit()
            with self.assertRaises(RuntimeError):
                with db:
                    db.execute('INSERT INTO completed VALUES (?,?,?,?,?,?)',('bon',0,0,42,1,1.))
                    raise RuntimeError('simulated interruption')
            db.close()
            db = open_db(path)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM completed').fetchone()[0],0)
            db.close()

    def test_export_detects_missing_shard_and_rejects_mixed_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(output_root=Path(d),world_size=2,groups=[0],methods=['bon'],
                                      bon_candidates=1,psp_candidates=1,require_complete=True)
            protocol = {'task_count':2}
            db = open_db(Path(d)/'metrics_rank0.sqlite')
            db.execute('INSERT INTO protocol VALUES (?)',(json.dumps(protocol),))
            db.commit()
            db.close()
            with self.assertRaises(SystemExit):
                export(args,protocol)
            self.assertFalse(json.loads((Path(d)/'status.json').read_text())['complete'])
            with self.assertRaises(ValueError):
                export(args,{'task_count':3})


def verify_native_memory_scorer(args, data, evaluator):
    """Run on GPU during smoke: identical metrics using an existing input image."""
    from PIL import Image
    from fashion_psp.experiments.run_difashion_stream_metrics import MemoryScorer
    from fashion_psp.evaluation.evaluate_fitb_offline_pools import Scorer, METRICS
    scorer = MemoryScorer(args,data,evaluator)
    task = data.tasks[0]
    path = data.gt(task)
    row = dict(task_index=0,step=50,terminal_step=50,image_path=path)
    scorer.memory = {}
    reference = Scorer.score(scorer,[row])[0]
    with Image.open(path) as image:
        actual = scorer.score_images([row],[image.convert('RGB')])[0]
    for key in METRICS:
        if abs(actual[key]-reference[key]) > 1e-6:
            raise AssertionError((key,reference[key],actual[key]))
    assert not scorer.memory
    print('Native scorer equivalence passed: all five metrics within 1e-6; no output images.',flush=True)
    del scorer


if __name__ == '__main__':
    unittest.main()
