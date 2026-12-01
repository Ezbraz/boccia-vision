import hashlib
import io
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_validation_cpu_comparison_v01 as cpu
from scripts import generate_extended_analysis_v01 as extended


class ValidationComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.audit=self.root/'cpu'
        self.audit.mkdir()
        self.reference=self.root/'tests'
        self.reference.mkdir()
        self.manifest=self.root/'manifest.csv'
        self.manifest.write_text('manifesto de teste',encoding='utf-8')
        self.card=extended.inputs.Card(self.root/'generic_real_aug_off_seed42','generic','real','off',42)
        self.card.weights_hash='a'*64
        self.card.manifest_hash=cpu.ev.sha(self.manifest)
        test_config=self.reference/'audit_config.json'
        test_config.write_text('{"device":"cpu"}',encoding='utf-8')
        hashes,summaries={},{}
        for test in cpu.audit.TESTS:
            folder=self.reference/self.card.name/test
            folder.mkdir(parents=True)
            cpu.audit.write_json(folder/'completed.json',{'provenance':dict(threads=2,torch='2.15.0+cu132',
                protocol='independent_generic_v1',matching_algorithm=cpu.audit.MATCHING_ALGORITHM)})
            hashes[test]=cpu.ev.sha(folder/'completed.json')
            (folder/'summary_confidence.csv').write_text('test summary\n',encoding='utf-8')
            summaries[test]=cpu.ev.sha(folder/'summary_confidence.csv')
        self.job=dict(run=self.card.name,source='real',augmentation='off',seed=42,torch='2.15.0+cu132',
            dependencies={'torch':'2.15.0+cu132'},selected=True,validation_files_sha256='c'*64,
            original=dict(weights_sha256=self.card.weights_hash,manifest_sha256=self.card.manifest_hash,
                          validation_fingerprint='b'*64,optimal_conf='0.4'),
            original_execution={'device':'0','reuse_reason':'GPU'},tests=hashes,test_summaries=summaries,
            test_audit_config_sha256=cpu.ev.sha(test_config))
        self.result=cpu.reference_identity(self.job)|cpu.audit.scores(800,200,206)|dict(
            map50_baseline=.85,map50_95_baseline=.64)
        self.card.validation=self.result|dict(device='0',optimal_conf='0.4',map50_baseline=.82)
        self.card.tests={test:self.result|dict(map50_baseline=.70,validation_optimal_conf=.4) for test in cpu.audit.TESTS}
        self.config=dict(purpose=cpu.PURPOSE,protocol_sha256=cpu.PROTOCOL_SHA,protocol=cpu.PROTOCOL,
            manifest_sha256=self.card.manifest_hash,independent_config_sha256=self.job['test_audit_config_sha256'],
            dependencies=self.job['dependencies'])
        cpu.audit.write_json(self.audit/'audit_config.json',self.config)

    def publish_fixture(self):
        p=self.audit/self.card.name
        (p/'operational').mkdir(parents=True)
        cpu.audit.write_json(p/'result.json',self.result)
        for file in ('per_image.csv','operational/matrix.csv'):
            (p/file).write_text('header\n',encoding='utf-8')
        files={f:cpu.ev.sha(p/f) for f in ('result.json','per_image.csv','operational/matrix.csv')}
        cpu.audit.write_json(p/'completed.json',dict(files_sha256=files,
            test_reference_sha256=self.job['tests'],test_summary_sha256=self.job['test_summaries'],
            test_audit_config_sha256=self.job['test_audit_config_sha256'],
            original_execution=self.job['original_execution'],dependencies=self.job['dependencies']))
        cpu.audit.write_csv(self.audit/'validation_cpu_summary.csv',
            [self.result|dict(result_sha256=files['result.json'])],cpu.RESULT_FIELDS)
        return p

    def args(self, reps=('05',)):
        return SimpleNamespace(gap_validation_csv=self.audit/'validation_cpu_summary.csv', representations=reps,
                               independent_audit_dir=self.reference,manifest=self.manifest)

    def test_complement_only_changes_gap_and_keeps_checkpoint_and_threshold(self):
        self.publish_fixture()
        source,_=extended.load_gap_validation(self.args(),[self.card])
        self.assertIsNone(extended.gap(self.card,'test_real','map50')[0])
        self.assertAlmostEqual(extended.gap(self.card,'test_real','map50',validation=source[self.card.name])[0],-15.)
        self.assertEqual(self.card.validation['map50_baseline'],.82)
        self.assertEqual(extended.load_gap_validation(self.args(('04',)),[self.card]),(None,{}))
        self.card.tests['test_real']['validation_optimal_conf']=.5
        self.assertIsNone(extended.gap(self.card,'test_real','f1_op',validation=source[self.card.name])[0])
        self.assertIsNone(extended.gap(self.card,'test_real','f1_op',validation={})[0])

    def test_csv_tampering_and_duplicate_are_rejected(self):
        self.publish_fixture()
        p=self.audit/'validation_cpu_summary.csv'
        values=cpu.audit.read_csv(p)
        cpu.audit.write_csv(p,values*2,cpu.RESULT_FIELDS)
        with self.assertRaises(ValueError):
            extended.load_gap_validation(self.args(),[self.card])
        values[0]['optimal_conf']='0.5'
        cpu.audit.write_csv(p,values,cpu.RESULT_FIELDS)
        with self.assertRaisesRegex(ValueError,'CSV complementar'):
            extended.load_gap_validation(self.args(),[self.card])

    def test_resumption_hashes_and_dry_run_without_runtime(self):
        p=self.publish_fixture()
        self.assertEqual(cpu.existing(self.audit,[self.job])[self.card.name]['fp'],200)
        (p/'per_image.csv').write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError,'Arquivo alterado'):
            cpu.existing(self.audit,[self.job])
        absent=self.root/'absent'
        with (patch.object(cpu,'build_plan',return_value=(absent,[self.job],self.config)),
              patch.object(cpu,'configure_runtime') as runtime,redirect_stdout(io.StringIO())):
            self.assertEqual(cpu.main(['--dry-run']),0)
            runtime.assert_not_called()
        self.assertFalse(absent.exists())

    def test_protocol_matches_independent_and_fingerprint_uses_prepared_bytes(self):
        self.assertEqual({key:cpu.PROTOCOL[key] for key in cpu.audit.cpu_validation_kwargs()},
                         cpu.audit.cpu_validation_kwargs())
        class Tensor:
            def __init__(self,value):
                self.value=value
            def numpy(self):
                return self
            def tobytes(self):
                return self.value
        sample=[('a.jpg',None,{'cls':Tensor(b'cls'),'bboxes':Tensor(b'boxes')},None,None)]
        inner=hashlib.sha256(b'photoclsboxes').hexdigest()
        self.assertEqual(cpu.prepared_fingerprint(sample,{'a.jpg':'photo'}),
                         hashlib.sha256(inner.encode()).hexdigest())


if __name__=='__main__':
    unittest.main()
