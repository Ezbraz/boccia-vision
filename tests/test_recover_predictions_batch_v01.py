import csv
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import recover_predictions_batch_v01 as batch


class RecoveryBatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.reference = self.root/'reference'
        self.out = self.root/'consolidated'
        self.out.mkdir()
        self.pilot = self.root/'approved'

    def test_plan_120_and_priority_selection(self):
        names=batch.recovery.selected_jobs(None,batch.audit.SEEDS[::-1])
        tasks=[(name,test) for name,_ in names for test in batch.audit.TESTS]
        self.assertEqual(len(tasks),120)
        self.assertEqual(len(set(tasks)),120)
        self.assertTrue(all(name.endswith('seed42') for name,_ in tasks[:24]))
        args=batch.parser().parse_args(['--sources','hybrid','--augmentation','on','--seeds','42','--tests','test_p1p2'])
        chosen=[(name,test) for name,(_,source,aug,seed) in names for test in batch.audit.TESTS
                if batch.selected(dict(seed=seed,source=source,augmentation=aug,test=test),args)]
        self.assertEqual(chosen,[batch.PILOT])

    def fixture(self, key=batch.PILOT):
        run,test=key
        reference=self.reference/run/test
        reference.mkdir(parents=True)
        protocol=dict(run=run,test=test,validation_optimal_conf=.4,weights_sha256='a'*64,
                      manifest_sha256='b'*64,test_sha256='c'*64,matching_algorithm=batch.audit.MATCHING_ALGORITHM)
        self.json(reference/'completed.json',dict(provenance=protocol))
        base=dict(image='a.jpg',confidence=.4,threshold_type='validation_optimal')
        batch.audit.write_csv(reference/'per_image.csv',[base|dict(tp=1,fp=1,fn=1)])
        batch.audit.write_csv(reference/'matched_detections.csv',[
            base|dict(pred_index=0,gt_index=2,pred_conf=.7,iou=.8,pred_center_x=2,pred_center_y=2),
        ])
        job=dict(run=run,test=test,images=1,seed=42,source='hybrid',augmentation='on',provenance=protocol,
                 reference_sha256={name:batch.evaluator.sha(reference/name) for name in batch.recovery.REFERENCE_FILES},
                 reference_summary_sha256='d'*64)
        self.pilot.mkdir()
        record=dict(image='a.jpg',class_id=0,pred_conf=.7,x1=1,y1=1,x2=3,y2=3)
        p=self.pilot/'predictions.csv'
        batch.audit.write_csv(p,[record|dict(pred_index=0,gt_index=2,status='TP',iou=.8),
                                 record|dict(pred_index=1,gt_index='',status='FP',iou='')])
        completion=dict(provenance=protocol|{'script_sha256':'e'*64},elapsed_seconds=3.5,rows=6,
                        prediction_reference_sha256=job['reference_sha256'],
                        predictions_sha256=batch.evaluator.sha(p))
        self.json(self.pilot/'completed.json',completion)
        return job, completion

    @staticmethod
    def json(path,value):
        path.write_text(json.dumps(value),encoding='utf-8')

    def test_copy_pilot_byte_for_byte_and_resume(self):
        job,_=self.fixture()
        expected=batch.verify(self.pilot,job,self.reference)
        with patch.object(batch,'pilot_details',side_effect=batch.verify) as validation:
            batch.import_pilot(self.pilot,self.out,job,self.reference)
            target=self.out/job['run']/job['test']
            self.assertEqual([p.name for p in sorted(target.iterdir())],sorted(batch.FILES))
            for file in batch.FILES:
                self.assertEqual((self.pilot/file).read_bytes(),(target/file).read_bytes())
            self.assertEqual(batch.import_pilot(self.pilot,self.out,job,self.reference),expected)
            self.assertEqual(validation.call_count,3)
            args=batch.parser().parse_args(['--run'])
            plan=dict(output=str(self.out),reference=str(self.reference),jobs=[job])
            with patch.object(batch.recovery,'recover_job') as worker, redirect_stdout(io.StringIO()):
                self.assertEqual(batch.execute(args,plan,self.pilot),0)
            worker.assert_not_called()
            status=batch.evaluator.read_json(self.out/'recovery_status.json')
            self.assertEqual(status['coverage']['verificado'],1)
            self.assertTrue((self.out/'recovery_manifest.csv').is_file())

    def test_invalid_hash_and_conflicting_counts_are_rejected(self):
        job,marker=self.fixture()
        changed=self.pilot/'predictions.csv'
        overwritten=changed.read_text().replace('0.7','0.6')
        changed.write_text(overwritten)
        with self.assertRaisesRegex(RuntimeError,'Hash'):
            batch.verify(self.pilot,job,self.reference)
        marker['predictions_sha256']=batch.evaluator.sha(changed)
        self.json(self.pilot/'completed.json',marker)
        with self.assertRaisesRegex(RuntimeError,'IoU ou confiança'):
            batch.verify(self.pilot,job,self.reference)

    def test_failure_report_never_adopts_incomplete_artifact(self):
        job,_=self.fixture(('generic_hybrid_aug_on_seed42','test_real'))
        plan=dict(output=str(self.out),reference=str(self.reference),jobs=[job])
        args=batch.parser().parse_args(['--run'])
        with (patch.object(batch.recovery,'recover_job',side_effect=subprocess.CalledProcessError(1,['auditor'])),
              redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO())):
            self.assertEqual(batch.execute(args,plan,self.pilot),1)
        errors=batch.evaluator.read_json(self.out/'errors.json')
        with (self.out/'recovery_manifest.csv').open(encoding='utf-8-sig') as stream:
            row=next(csv.DictReader(stream))
        self.assertEqual(errors[0]['test'],'test_real')
        self.assertEqual(row['state'],'erro')
        self.assertFalse((self.out/job['run']/job['test']).exists())

    def test_worker_uses_new_output_and_promotes_only_after_validation(self):
        job,_=self.fixture(('generic_hybrid_aug_on_seed42','test_real'))
        reference=self.reference/job['run']/job['test']
        snapshots={p:p.read_bytes() for p in reference.iterdir()}
        destination=self.out/job['run']/job['test']
        job['provenance']['threads']=2
        marker=batch.evaluator.read_json(self.pilot/'completed.json')
        marker['provenance']['threads']=2
        self.json(self.pilot/'completed.json',marker)
        plan=dict(output=str(self.out),reference=str(self.reference),validation_csv='validation.csv',test_summary='test.csv')
        args=batch.parser().parse_args(['--root',str(self.root),'--run'])
        staging=[]
        def subprocess_fixture(command,check):
            stage=Path(command[command.index('--output')+1])
            self.assertFalse(stage.exists())
            self.assertTrue(stage.is_relative_to(self.out))
            self.assertEqual(command[command.index('--export-predictions-reference')+1],str(self.reference))
            self.assertIn('--run',command)
            staging.append(stage)
            shutil.copytree(self.pilot,stage/job['run']/job['test'])
        def validate(path,task):
            self.assertFalse(destination.exists())
            return batch.verify(path,task,self.reference)['predictions_sha256']
        with patch.object(batch.recovery.subprocess,'run',side_effect=subprocess_fixture):
            with self.assertRaisesRegex(RuntimeError,'rejeitado'):
                batch.recovery.recover_job(args,plan,job,verify=lambda *_: batch.audit.require(False,'rejeitado'))
            self.assertFalse(destination.exists())
            status,_=batch.recovery.recover_job(args,plan,job,verify=validate)
        self.assertEqual(status,'publicado')
        self.assertNotEqual(staging[0],staging[1])
        self.assertEqual({p.name for p in destination.iterdir()},set(batch.FILES))
        self.assertTrue(all(p.read_bytes()==content for p,content in snapshots.items()))

    def test_protects_original_audits_and_pilot(self):
        audits=self.root/'runs/confidence_audit_independent_v01_greedy'
        audits.mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError,'separada'):
            batch.protect_output(self.root,audits/'some/child',self.pilot)
        with self.assertRaisesRegex(RuntimeError,'separada'):
            batch.protect_output(self.root,self.pilot,self.pilot)
        batch.protect_output(self.root,self.out,self.pilot)


if __name__=='__main__':
    unittest.main()
