import json
from pathlib import Path
from contextlib import redirect_stdout
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts import audit_confidence_independent_v01 as audit
from scripts import evaluate_experiment_cpu as evaluator
from scripts import generate_extended_analysis_v01 as extended
from scripts import recover_predictions_v01 as recovery


class ExtendedAnalysisTests(unittest.TestCase):
    def test_recovery_dry_run_and_hash_verified_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            boxes=target/'predictions.csv'
            boxes.write_text('image,pred_index\nphoto,0\n')
            expected={'run':'generic_real_aug_off_seed42','test':'test_real','matching_algorithm':audit.MATCHING_ALGORITHM}
            reference={'per_image.csv':'fixture'}
            record=dict(provenance=expected,reference_sha256=reference)
            (target/'completed.json').write_text(json.dumps(dict(provenance=expected,prediction_reference_sha256=reference,
                                                                 predictions_sha256=evaluator.sha(boxes))))
            self.assertEqual(recovery.checked_target(target,record),evaluator.sha(boxes))
            boxes.write_text('changed')
            with self.assertRaisesRegex(RuntimeError,'Hash das previsões'):
                recovery.checked_target(target,record)
        plan=dict(output='unused',jobs=[])
        with patch.object(recovery,'build_plan',return_value=plan), patch.object(recovery,'execute') as execute:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(recovery.main(['--dry-run']),0)
            execute.assert_not_called()

    def test_localization_focus_and_configuration_support(self):
        np.testing.assert_allclose(extended.near_zero_percent([0,2,9,11],[0,1,5]),[25,25])
        merged=pd.DataFrame(dict(evaluation=['test_real']*2,source=['real','synthetic'],augmentation=['on','on'],
                                 row=[0,0],col=[0,0],gt=[2,5],tp=[1,4],fn=[1,1]))
        result=extended.spatial_configurations(merged,3)
        self.assertTrue(pd.isna(result.recall_pct.iloc[0]))
        self.assertEqual(result.recall_pct.iloc[1],80)
        self.assertEqual(extended.spatial_error_limit({'a':pd.DataFrame({'mean_px':[1,3]}),
                                                      'b':pd.DataFrame({'mean_px':[5,np.nan]})}),5)

    def test_cost_chart_uses_neutral_labels(self):
        args=extended.arguments(['--seeds','42','--sources','real'])
        data=pd.DataFrame(dict(source=['real'],delta=[4],unit=['min'],outcome=['ganho']))
        fig,ax=extended.plt.subplots()
        extended.augmentation_axis(ax,'direcao',data,'training_time',args)
        self.assertEqual(ax.get_legend_handles_labels()[1],['Aumento','Empate','Redução'])
        extended.plt.close(fig)

    def test_paired_delta_and_incomplete_or_conflicting_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards = []
            for aug in ('off', 'on'):
                card = extended.inputs.Card(root / aug, 'generic', 'real', aug, 42)
                card.path.mkdir()
                card.architecture, card.epochs = 'YOLO26S', 2
                job = dict(mode=card.mode, seed=42, source='real', manifest_sha256='manifest',
                           initial_weights_sha256='weights', ultralytics='8.4.216', torch='test',
                           train_args={'scale': .1 if aug == 'on' else 0, 'batch': 2})
                (card.path / 'job.json').write_text(json.dumps(job))
                (card.path / 'args.yaml').write_text(json.dumps(job['train_args']))
                cards.append(card)
            data = pd.DataFrame([dict(**extended.identity(card, 'validation'), metric='map50_95', value=value)
                                 for card, value in zip(cards, (43., 49.))])
            row = extended.paired(data, cards, .001).iloc[0]
            self.assertEqual((row.delta, row.outcome, row.unit), (6., 'ganho', 'pp'))
            self.assertTrue(pd.isna(extended.paired(data.iloc[:1], cards, .001).iloc[0].delta))
            bad = cards[1].path / 'job.json'
            job['train_args']['batch'] = 4
            bad.write_text(json.dumps(job))
            result = extended.paired(data, cards, .001).iloc[0]
            self.assertIn('batch', result.reason)
            self.assertTrue(pd.isna(result.delta))

    def test_gap_requires_same_protocol_and_checkpoint(self):
        card = extended.inputs.Card(Path('run'), 'generic', 'real', 'on', 42)
        config = dict(imgsz='960', match_iou='.5', nms_iou='.7', max_det='300', ultralytics='8.4.216',
                      device='cpu', weights_sha256='weights', validation_fingerprint='val', optimal_conf='.4')
        card.validation = config | dict(map50_95_baseline='.50')
        card.tests['test_real'] = config | dict(map50_95_baseline='.60')
        self.assertAlmostEqual(extended.gap(card, 'test_real', 'map50_95')[0], 10.)
        card.validation['device'] = '0'
        self.assertIsNone(extended.gap(card, 'test_real', 'map50_95')[0])
        card.validation['device'] = 'cpu'
        card.tests['test_real']['weights_sha256'] = 'different'
        self.assertIn('weights', extended.gap(card, 'test_real', 'map50_95')[1])

    def test_density_counts_and_seed_aggregation(self):
        df = pd.DataFrame(dict(gt_instances=[2, 3, 0], tp=[2, 1, 0], fp=[0, 3, 0], fn=[0, 2, 0]))
        result = pd.DataFrame(extended.density_rows(df, {})).set_index('density')
        self.assertEqual((result.loc['1–5', 'tp'], result.loc['1–5', 'fn']), (3, 2))
        self.assertAlmostEqual(result.loc['1–5', 'f1_op'], 6/11)
        self.assertTrue(pd.isna(result.loc['0', 'recall_op']))
        self.assertTrue(pd.isna(result.loc['>50', 'fp_per_image']))
        values = pd.DataFrame(dict(source=['real', 'real'], seed=[42, 123], f1_op=[.2, .8]))
        summary = extended.aggregate_models(values, ['source'], ['f1_op']).iloc[0]
        self.assertEqual(summary['mean'], .5)
        self.assertEqual(summary['seeds'], '42;123')

    @staticmethod
    def spatial_sample():
        gt = pd.DataFrame(dict(image=['scene','scene'], gt_index=[0,1], annotation_line=[1,2], class_id=[0,0],
                               x=[.25,.99], y=[.25,.99], w=[.2,.01], h=[.4,.02],
                               image_w=[20,20], image_h=[10,10], size960=[192,12]))
        matched = pd.DataFrame(dict(image=['scene'], gt_index=[0], pred_index=[7], confidence=[.4],
                                    iou=[.75], pred_conf=[.8], gt_center_x=[5.], gt_center_y=[2.5],
                                    pred_center_x=[8.], pred_center_y=[6.5], gt_size_input_px=[192],
                                    center_error_px=[5.], center_error_norm=[1.25], gt_size_original_px=[4.]))
        audited = pd.DataFrame(dict(image=['scene'], tp=[1], fp=[1], fn=[1], gt_instances=[2], predictions=[2]))
        return matched, gt, audited

    def test_gt_indices_signed_errors_normalization_and_size(self):
        matched, gt, audited = self.spatial_sample()
        joined = extended.join_matches(matched, gt, audited)
        row = joined.iloc[0]
        self.assertEqual((row.dx,row.dy,row.center_px,row.iou), (3,4,5,.75))
        self.assertAlmostEqual(row.center_diagonal, 5/np.hypot(20,10))
        self.assertEqual(row.center_bbox, 1.25)
        with self.assertRaisesRegex(ValueError, 'Centro GT'):
            extended.join_matches(matched.assign(gt_index=1), gt, audited)
        with self.assertRaisesRegex(ValueError, 'IoU'):
            extended.join_matches(matched.assign(iou=.5), gt, audited)
        objects = gt.assign(detected=[True,False])
        by_size = pd.DataFrame(extended.size_rows(objects, joined, {})).set_index('size')
        self.assertEqual((by_size.loc['8–<16','fn'], by_size.loc['8–<16','recall']), (1,0.))
        self.assertTrue(pd.isna(by_size.loc['4–<8','recall']))
        grid = extended.spatial_counts(objects, 2, 2)
        self.assertEqual(grid['gt'].sum(), 2)
        self.assertEqual(grid['fn'].sum(), 1)
        self.assertTrue(grid.recall.isna().all())
        self.assertEqual(extended.spatial_counts(objects, 2, 1).recall.tolist()[0], 1)

    def test_verified_prediction_export_and_missing_dimensions(self):
        matched, gt, counts = self.spatial_sample()
        pairs = extended.join_matches(matched, gt, counts)
        self.assertTrue(extended.add_dimensions(pairs,pd.DataFrame()).area_ratio.isna().all())
        sample = [('scene',dict(conf=torch.tensor([.2,.75,.9]),cls=torch.zeros(3)),None,
                   np.array([[0,0,1,1],[6,4.5,10,8.5],[3,4,5,6]]),None)]
        mapping = [dict(image='scene',pred_index=1,gt_index=0,iou=.75)]
        rows = list(audit.prediction_rows(sample,.4,mapping))
        self.assertEqual([r['status'] for r in rows], ['TP','FP'])
        self.assertEqual([r['pred_index'] for r in rows], [1,2])
        dim = extended.add_dimensions(pairs.assign(pred_index=1),pd.DataFrame(rows)).iloc[0]
        self.assertEqual((dim.width_error_px,dim.height_error_px,dim.area_ratio), (0,0,1))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            fields=('run','test','weights_sha256','manifest_sha256','test_sha256','validation_fingerprint',
                    'validation_optimal_conf','validation_device','torch','ultralytics','threads','protocol','matching_algorithm')
            provenance=dict.fromkeys(fields,'same')
            (path/'completed.json').write_text(json.dumps(dict(provenance=provenance)))
            details=[dict(image='scene',threshold_type='validation_optimal',confidence=.4,tp=1,fp=1,fn=0)]
            audited_matches=[dict(image='scene',threshold_type='validation_optimal',confidence=.4,gt_index=0,pred_index=1,
                           iou=.75,pred_conf=.75,pred_center_x=8,pred_center_y=6.5)]
            audit.write_csv(path/'per_image.csv',details)
            audit.write_csv(path/'matched_detections.csv',audited_matches)
            hashes=audit.check_prediction_reference(details,audited_matches,path,provenance,evaluator)
            self.assertEqual(hashes['per_image.csv'],evaluator.sha(path/'per_image.csv'))
            with self.assertRaisesRegex(RuntimeError,'counts changed'):
                audit.check_prediction_reference([details[0]|{'fp':2}],audited_matches,path,provenance,evaluator)

    def test_selection_board_and_index(self):
        data=pd.DataFrame(dict(image=['c','a','b'],fp=[2,4,0]))
        self.assertEqual(extended.select_examples(data,'fp',1,42).image.tolist(),['a'])
        self.assertEqual(extended.select_examples(data,'random',2,42).image.tolist(),
                         extended.select_examples(data.iloc[::-1],'random',2,42).image.tolist())
        matched, gt, counts = self.spatial_sample()
        pairs=extended.join_matches(matched,gt,counts)
        card=extended.inputs.Card(Path('model'),'generic','real','on',42)
        card.tests['test_real']={'confidence':'.4'}
        chart,full=extended.draw_board(np.zeros((10,20,3),dtype=np.uint8),'scene',
                          [('model',(counts,pairs,gt.assign(detected=[True,False]),pd.DataFrame()))],
                          {'model':card},'test_real')
        self.assertFalse(full)
        with tempfile.TemporaryDirectory() as tmp:
            args=extended.arguments(['--formats','pdf','--dpi','60','--pilot'])
            writer=extended.base.Figures(Path(tmp),args,'generic')
            writer.save(chart,'07_qualitative','pilot',title='Teste',rep='07',metric='qualitative',
                        dataset='test_real',n=1,expected=1,preliminary=not full)
            self.assertTrue((Path(tmp)/writer.index[0]['file']).is_file())
            self.assertEqual(writer.index[0]['status'],'Preliminar')

    def test_full_detail_plots_with_undefined_cells(self):
        matched, gt, counts = self.spatial_sample()
        key=dict(run='model',mode='generic',source='real',augmentation='on',seed=42,evaluation='test_real')
        objects=gt.assign(detected=[True,False])
        pairs=extended.add_dimensions(extended.join_matches(matched,gt,counts),pd.DataFrame()).assign(**key)
        image=counts.assign(**key,missed_gt=.5,incorrect_predictions=.5)
        confidence=pd.DataFrame([
            dict(**key,threshold_type=kind,confidence=value,tp=1,fp=1,fn=1,**extended.operational(1,1,1))
            for kind,value in [('fixed',.25),('validation_optimal',.4)]
        ])
        figures=dict(density=pd.DataFrame(extended.density_rows(counts,key)), confidence=confidence,
                     image=image, matches=pairs, spatial=extended.spatial_counts(objects,2,2).assign(**key),
                     sizes=pd.DataFrame(extended.size_rows(objects,pairs,key)),
                     localization=pd.DataFrame(extended.localization_rows(pairs,key)))
        self.assertEqual(extended.errors_by_model(image).loc[0,'missed_gt'],.5)
        args=extended.arguments(['--formats','svg','--datasets','test_real','--sources','real',
                                 '--augmentation','on','--seeds','42','--grid-size','2'])
        with tempfile.TemporaryDirectory() as tmp:
            writer=extended.base.Figures(Path(tmp),args,'generic')
            extended.detail_plot(writer,figures,'test_real',args)
            extended.localization_plots(writer,figures,args)
            self.assertTrue(any('recall_spatial'==row['metric'] for row in writer.index))
            self.assertTrue(any('size/' in row['file'] for row in writer.index))
            self.assertFalse(any('dimensions/' in row['file'] for row in writer.index))


if __name__=='__main__':
    unittest.main()
