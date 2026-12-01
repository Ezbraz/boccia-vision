import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics.utils.metrics import ConfusionMatrix, box_iou

from scripts.audit_confidence_independent_v01 import VERSION, aggregate, match_boxes


class AuditMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if ultralytics.__version__ != VERSION:
            raise RuntimeError(f'Tests require Ultralytics {VERSION}, found {ultralytics.__version__}')

    def test_native_pairs_and_counts(self):
        box = (0, 0, 10, 10)
        shifted = (2, 0, 12, 10)
        cases = [
            ('simple', [box], [box], [.9], [(0, 0)], (1, 0, 0)),
            ('competing predictions', [box], [box, shifted], [.8, .9], [(0, 1)], (1, 1, 0)),
            ('competing GTs', [box, shifted], [box, box], [.8, .9], [(0, 1), (1, 0)], (2, 0, 0)),
            ('equal confidence', [box], [box, shifted], [.9, .9], [(0, 0)], (1, 1, 0)),
            ('equal IoU across GTs', [box, box], [box], [.9], [(0, 0)], (1, 0, 1)),
            ('IoU exactly 0.50', [box], [(0, 0, 5, 10)], [.9], [], (0, 1, 1)),
            ('confidence exactly at threshold', [box], [box], [.25], [], (0, 0, 1)),
            ('original prediction index', [box], [box, shifted], [.25, .9], [(0, 1)], (1, 0, 0)),
            ('no predictions', [box], [], [], [], (0, 0, 1)),
            ('no annotations', [], [box, box], [.25, .9], [], (0, 1, 0)),
            ('both empty', [], [], [], [], (0, 0, 0)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for number, case in enumerate(cases):
                name, gt_boxes, pred_boxes, confs, expected_pairs, expected_counts = case
                with self.subTest(case=name):
                    gt = self.box_batch(gt_boxes)
                    pred = self.box_batch(pred_boxes)
                    pred['conf'] = torch.tensor(confs, dtype=torch.float32)
                    cm = ConfusionMatrix(names={0: 'ball'}, save_matches=True)
                    cm.process_batch(pred, gt, conf=.25, iou_thres=.5)
                    # Native TP records are emitted in GT order. Index markers also
                    # distinguish duplicate boxes and survive native confidence filtering.
                    missed = {int(idx) for idx in cm.matches['FN']['keypoints']}
                    native_pairs = list(zip(
                        (idx for idx in range(len(gt_boxes)) if idx not in missed),
                        (int(idx) for idx in cm.matches['TP']['keypoints']),
                        strict=True,
                    ))
                    native_counts = (cm.matrix[0, 0], cm.matrix[0, 1], cm.matrix[1, 0])
                    self.assertEqual(native_pairs, expected_pairs)
                    self.assertEqual(native_counts, expected_counts)

                    iou = box_iou(gt['bboxes'], pred['bboxes'])
                    if name == 'IoU exactly 0.50':
                        self.assertEqual(iou.item(), .5)
                    expected = [(gi, pi, iou[gi, pi].item()) for gi, pi in native_pairs]
                    self.assertEqual(match_boxes(gt['bboxes'], pred['bboxes'], pred['conf'], .25, np), expected)

                    sample = ('image.jpg', pred, gt, pred['bboxes'].numpy(), gt['bboxes'].numpy())
                    summary, _, _, _, matches = aggregate(
                        [sample], .25, {}, ConfusionMatrix, np, Path(tmp) / str(number), False,
                    )
                    self.assertEqual(tuple(summary[k] for k in ('tp', 'fp', 'fn')), native_counts)
                    self.assertEqual([(m['gt_index'], m['pred_index'], m['iou']) for m in matches], expected)

    @staticmethod
    def box_batch(boxes):
        return {
            'bboxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            'cls': torch.zeros(len(boxes)),
            'keypoints': torch.arange(len(boxes)),
        }


if __name__ == '__main__':
    unittest.main()
