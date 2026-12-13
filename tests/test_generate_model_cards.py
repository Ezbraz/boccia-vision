from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from zipfile import ZIP_STORED, ZipFile

from PIL import Image
import yaml

from scripts import generate_model_cards as cards
from scripts import export_representations_review as review


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pages(path):
    return len(re.findall(rb'/Type\s*/Page\b', path.read_bytes()))


class ModelCardsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cli = [
            '--runs-dir', str(self.root / 'runs'),
            '--manifest', str(self.root / 'manifest.csv'),
            '--validation-audit-dir', str(self.root / 'validation'),
            '--independent-audit-dir', str(self.root / 'independent'),
            '--test-summary', str(self.root / 'cpu.csv'),
            '--matrix-transcriptions', str(self.root / 'matrices.csv'),
            '--output', str(self.root / 'output'),
        ]
        self.args = cards.parser().parse_args(self.cli + ['--sources', 'hybrid', '--augmentation', 'on', '--seeds', '42'])
        self.manifest_rows = [
            dict(role=role, output_name=name, annotations=n, train_hybrid=selected, train_real=selected, train_synthetic=selected)
            for role, name, n, selected in [
                ('pool', 'a.jpg', 3, 1), ('pool', 'b.jpg', 100, 0), ('val', 'c.jpg', 2, 0),
                *((test, f'{i}.jpg', 2, 0) for i, test in enumerate(cards.TESTS)),
            ]
        ]
        write_csv(self.args.manifest, self.manifest_rows)
        self.card = cards.selected_cards(self.args)[0]
        self.make_run(self.card)

    def write_transcription(self, **changes):
        path = self.card.path / 'confusion_matrix.png'
        if not path.exists():
            Image.new('RGB', (6, 6)).save(path)
        row = dict(run=self.card.name, image_path=str(path), image_sha256=cards.sha(path),
                   tp=1, fp=7, fn=1, status='verified', orientation=cards.MATRIX_ORIENTATION,
                   verification='visual_png_absolute') | changes
        write_csv(self.args.matrix_transcriptions, [row])

    def test_transcribed_matrix_requires_matching_identity_path_hash_and_count(self):
        self.write_transcription()
        card = cards.scan_cards(self.args)[0]
        self.assertEqual([card.original_matrix[k] for k in ('tp', 'fp', 'fn')], [1, 7, 1])
        for fields, expected in (
            ({'image_path': 'outro.png'}, 'não pertence'),
            ({'image_sha256': 'a'*64}, 'SHA-256'),
            ({'orientation': 'reference_rows'}, 'Orientação'),
            ({'fn': 2}, 'Instâncias GT'),
        ):
            with self.subTest(expected=expected):
                self.write_transcription(**fields)
                card = cards.scan_cards(self.args)[0]
                self.assertTrue(any(expected in reason for reason in card.conflicts))
                self.assertFalse(card.original_matrix)
        for fields in ({'status': 'pending'}, {'run': 'outro_modelo'}):
            self.write_transcription(**fields)
            card = cards.scan_cards(self.args)[0]
            self.assertFalse(card.original_matrix)
            self.assertTrue(any('sem conferência' in reason for reason in card.missing))

    def test_numeric_matrix_takes_precedence_and_checks_orientation(self):
        self.write_transcription(image_sha256='a'*64)
        path = self.card.path / 'confusion_matrix.csv'
        rows = [dict(predicted_true='ball', ball=1, background=5),
                dict(predicted_true='background', ball=1, background='')]
        write_csv(path, rows)
        result = cards.scan_cards(self.args)[0]
        self.assertEqual(result.original_matrix['verification'], 'numeric_absolute_csv')
        self.assertEqual(result.original_matrix['fp'], 5)
        write_csv(path, rows[::-1])
        self.assertTrue(any('Orientação inválida' in item for item in cards.scan_cards(self.args)[0].conflicts))

    def test_both_tables_and_map_legend_keep_metrics(self):
        self.write_transcription()
        self.write_validation([self.validation_row()])
        card = cards.scan_cards(self.args)[0]
        original_metrics = dict(card.peak)
        original_validation = dict(card.validation)
        figure = cards.draw_card(card, 'test', '2026-12-01', {})
        text = {obj.get_text() for obj in figure.texts}
        self.assertIn(cards.MAP_GAP_LEGEND, text)
        self.assertIn('20,00 p.p.', text)
        self.assertIn('Modelo híbrido com aumento de dados - Semente 42', text)
        self.assertIn('A26', text)
        self.assertIn('Precisão', text)
        self.assertIn('Precisão¹', text)
        self.assertIn('Validação com limiar individual', text)
        self.assertIn('Limiar de validação', text)
        self.assertAlmostEqual(cards.map_gap(card.peak), 20)
        self.assertIsNone(cards.map_gap({}))
        tables = [table for ax in figure.axes for table in ax.tables]
        self.assertEqual(len(tables), 2)
        for table, fp in zip(tables, ('7', '0')):
            self.assertEqual(table[0,0].get_text().get_text(), 'Predição / referência')
            self.assertEqual([table[index].get_text().get_text() for index in [(1,1),(1,2),(2,1),(2,2)]],
                             ['1', fp, '1', '—'])
        self.assertEqual(card.peak, original_metrics)
        self.assertEqual(card.validation, original_validation)
        figure.clear()

    def test_review_zip_preserves_pdfs_and_skips_single_card_generation(self):
        base = self.root / 'runs/model_cards_v01'
        complete = base / '20260101_batch'
        pilot = base / '20260102_pilot'
        for generation, count in ((complete, 30), (pilot, 1)):
            for extension in ('png', 'pdf'):
                (generation / 'generic' / extension).mkdir(parents=True)
            for i in range(count):
                file = f'generic_model_{i}'
                Image.new('RGB', (4,4)).save(generation / 'generic/png' / f'{file}.png')
                (generation / 'generic/pdf' / f'{file}.pdf').write_bytes(b'%PDF-original-'+bytes([i]))
            for filename in ('Apendice_A_Generic.pdf', 'model_cards_summary.csv', 'coverage.csv',
                             'original_confusion_matrices.csv', 'generation_config.json'):
                (generation / filename).write_bytes(filename.encode())
        export = self.root / 'export'
        export.mkdir()
        with redirect_stdout(io.StringIO()):
            review.export_group(review.CARD_GROUP, 'model_cards_v01', 1, root=self.root, output=export)
        with ZipFile(export / f'{review.CARD_GROUP}.zip') as archive:
            names = archive.namelist()
            self.assertEqual(sum(name.endswith('.jpg') for name in names), 30)
            self.assertEqual(sum(name.endswith('.pdf') for name in names), 31)
            self.assertFalse(any(pilot.name in name for name in names))
            self.assertIn('manifest_exportacao.csv', names)
            self.assertIn(f'{complete.name}/original_confusion_matrices.csv', names)
            for name in (name for name in names if name.endswith('.pdf')):
                self.assertEqual(archive.getinfo(name).compress_type, ZIP_STORED)
                self.assertEqual(archive.read(name), (base / name).read_bytes())

    def make_run(self, card):
        path = card.path
        (path / 'weights').mkdir(parents=True)
        (path / 'weights/best.pt').write_bytes(card.name.encode())
        settings = dict(imgsz=640, batch=4, patience=3, optimizer='SGD', lr0=.02, epochs=6)
        (path / 'job.json').write_text(json.dumps(dict(
            mode=card.mode, source=card.source, seed=card.seed, augmentation=card.augmentation,
            manifest_sha256=cards.sha(self.args.manifest), weights='yolo26s.pt', train_args=settings,
        )), encoding='utf-8')
        (path / 'args.yaml').write_text(yaml.safe_dump(dict(
            **settings, name=card.name, seed=card.seed, model='yolo26s.pt', data=f'{card.mode}/{card.source}/data.yaml',
        )), encoding='utf-8')
        (path / 'completed.json').write_text('{"epochs_completed":3,"last_epoch":"3"}', encoding='utf-8')
        write_csv(path / 'results.csv', [
            {' epoch ': i, 'time': i * 10, 'train/box_loss': 1 / i, 'val/box_loss': 2 / i,
             **dict(zip(cards.TRAIN_METRICS, metrics))}
            for i, metrics in enumerate([(.9, .91, .92, .3), (.7, .71, .8, .6), (.5, .51, .7, .6)], 1)
        ])

    def validation_row(self):
        return dict(
            run=self.card.name, source='hybrid', seed=42, augmentation='on', split='val', images=1,
            gt_instances=2, weights_sha256=cards.sha(self.card.path / 'weights/best.pt'),
            manifest_sha256=cards.sha(self.args.manifest), validation_fingerprint='b' * 64, imgsz=640,
            threshold_type='optimal', confidence=.4, optimal_conf=.4, f1_curve_peak=.7,
            tp=1, fp=0, fn=1, precision_at_conf=1, recall_at_conf=.5, f1_at_conf=2 / 3,
            match_iou=.5, nms_iou=.7, max_det=300, ultralytics='8.4.216', device='0',
        )

    def independent_row(self, **updates):
        return self.validation_row() | dict(
            test='test_real', threshold_type='validation_optimal', validation_optimal_conf=.4,
            test_sha256='a' * 64, matching_algorithm=cards.MATCHING,
            map50_baseline=.8, map50_95_baseline=.65,
        ) | updates

    def write_validation(self, rows):
        write_csv(self.args.validation_audit_dir / 'validation_thresholds_generic_v01.csv', rows)

    def write_independent(self, rows):
        write_csv(self.args.independent_audit_dir / 'summary_confidence.csv', rows)

    def test_normalization_and_same_peak_epoch(self):
        history = cards.load_history(self.card.path / 'results.csv')
        self.assertEqual([row['epoch'] for row in history], [1, 2, 3])
        peak = cards.peak_epoch(history)
        self.assertEqual(peak['epoch'], 2)
        self.assertEqual([peak[k] for k in cards.TRAIN_METRICS], [.7, .71, .8, .6])
        scan = cards.scan_cards(self.args)[0]
        self.assertEqual(scan.settings['imgsz'], 640)
        self.assertEqual(scan.total, 30)

    def test_manifest_selection(self):
        result = cards.dataset_counts(cards.read_csv(self.args.manifest), 'hybrid')
        self.assertEqual(result['train'], [1, 3])
        self.assertEqual(result['val'], [1, 2])
        self.assertEqual(result['test_blue'], [1, 2])

    def test_matches_model_and_selects_validation_optimum(self):
        row = self.validation_row()
        self.write_validation([row | {'threshold_type': 'fixed', 'confidence': '.75'}, row,
                               row | {'run': 'generic_real_aug_off_seed123', 'confidence': '.80'}])
        self.write_independent([self.independent_row(threshold_type='fixed', map50_baseline=.99),
                                self.independent_row()])
        result = cards.scan_cards(self.args)[0]
        self.assertFalse(result.conflicts)
        self.assertEqual(result.validation['peak_confidence'], .4)
        self.assertEqual(result.tests['test_real']['map50_baseline'], '0.8')
        self.assertTrue(any('Test Blue' in item for item in result.missing))

    def test_rejects_legacy_mismatches_and_duplicates(self):
        self.write_validation([self.validation_row()])
        variants = [
            (self.independent_row(matching_algorithm=''), 'legada'),
            (self.independent_row(weights_sha256='d' * 64), 'checkpoint'),
            (self.independent_row(validation_fingerprint='d' * 64), 'fingerprint'),
            (self.independent_row(confidence=.6), 'limiar'),
        ]
        for row, message in variants:
            with self.subTest(message=message):
                self.write_independent([row])
                result = cards.scan_cards(self.args)[0]
                self.assertTrue(any(message in x for x in result.conflicts), result.conflicts)
                self.assertNotIn('test_real', result.tests)
        self.write_independent([self.independent_row()] * 2)
        self.assertIn('duplicado', cards.scan_cards(self.args)[0].conflicts[0])

    def test_conflicting_validation_batches(self):
        row = self.validation_row()
        self.write_validation([row])
        write_csv(self.args.validation_audit_dir / 'lote' / 'summary_confidence.csv',
                  [row | {'f1_curve_peak': .9}])
        result = cards.scan_cards(self.args)[0]
        self.assertTrue(any('conflitantes' in x for x in result.conflicts))

    def test_completed_independent_job_before_consolidation(self):
        self.write_validation([self.validation_row()])
        row = self.independent_row()
        folder = self.args.independent_audit_dir / self.card.name / 'test_real'
        write_csv(folder / 'summary_confidence.csv', [row])
        result = cards.scan_cards(self.args)[0]
        self.assertNotIn('test_real', result.tests)
        link = ('run', 'test', 'weights_sha256', 'manifest_sha256', 'test_sha256',
                'validation_fingerprint', 'validation_optimal_conf', 'matching_algorithm')
        (folder / 'completed.json').write_text(json.dumps({'provenance': {key: row[key] for key in link}}))
        result = cards.scan_cards(self.args)[0]
        self.assertFalse(result.conflicts)
        self.assertIn('test_real', result.tests)

    def test_partial_cards_pages_and_appendix_order(self):
        other = cards.Card(self.card.path.with_name('generic_hybrid_aug_on_seed123'), 'generic', 'hybrid', 'on', 123)
        self.make_run(other)
        select = ['--sources', 'hybrid', '--augmentation', 'on', '--seeds', '123', '42', '--allow-partial', '--dpi', '90']
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cards.main(self.cli + select + ['--dry-run']), 0)
            self.assertFalse((self.root / 'output').exists())
            self.assertEqual(cards.main(self.cli + select), 0)
        generation, = (self.root / 'output').iterdir()
        names = [self.card.name, other.name]
        config = cards.read_json(generation / 'generation_config.json')
        self.assertEqual(config['order'], names)
        appendix = generation / cards.APPENDICES['generic']
        import fitz
        with fitz.open(appendix) as doc:
            self.assertEqual(len(doc), 4)
            toc = doc.get_toc()
            self.assertEqual(len(toc), 6)
            self.assertEqual(toc[-2][2], 3)
            self.assertEqual(toc[-1][2], 4)
            self.assertTrue(toc[-2][1].startswith('A26'))
            self.assertTrue(toc[-1][1].startswith('A27'))
            self.assertIn('APÊNDICE A', doc[0].get_text())
            self.assertIn('Como interpretar as fichas', doc[1].get_text())
        self.assertEqual(config['layout_version'], 'V04')
        self.assertEqual([r['run'] for r in cards.read_csv(generation / 'model_cards_summary.csv')], names)
        self.assertEqual([r['status'] for r in cards.read_csv(generation / 'coverage.csv')], ['Preliminar'] * 2)
        for name in names:
            pdf = generation / 'generic/pdf' / f'{name}.pdf'
            self.assertEqual(pages(pdf), 1)
            size = re.search(rb'/MediaBox \[ 0 0 ([\d.]+) ([\d.]+) \]', pdf.read_bytes())
            self.assertAlmostEqual(float(size[1]), 210 / 25.4 * 72, places=3)
            self.assertAlmostEqual(float(size[2]), 297 / 25.4 * 72, places=3)
            with Image.open(generation / 'generic/png' / f'{name}.png') as image:
                self.assertAlmostEqual(image.info['dpi'][0], 90, places=1)


if __name__ == '__main__':
    unittest.main()
