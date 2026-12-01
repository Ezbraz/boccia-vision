from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import generate_analysis_v01 as analysis


class AnalysisTests(unittest.TestCase):
    def test_statistics_and_individual_f1(self):
        values = [10, 20, 30, 40, 100]
        stats = analysis.statistics(values)
        self.assertEqual(stats['mean'], 40)
        self.assertAlmostEqual(stats['sd'], np.std(values, ddof=1))
        self.assertEqual((stats['q1'], stats['median'], stats['q3'], stats['iqr']), (20, 30, 40, 20))
        self.assertIsNone(analysis.statistics([10])['sd'])
        self.assertIsNone(analysis.statistics([])['mean'])
        cards = self.sample_cards(Path('.'))
        cards[0].validation.update(precision_at_conf=.1, recall_at_conf=.9, f1_at_conf=.18)
        cards[1].validation.update(precision_at_conf=.9, recall_at_conf=.1, f1_at_conf=.18)
        frame = pd.DataFrame(analysis.observations(cards))
        metrics = frame[frame.evaluation == 'validation'].groupby('metric').value.mean()
        self.assertEqual(metrics['precision_op'], 50)
        self.assertEqual(metrics['recall_op'], 50)
        self.assertEqual(metrics['f1_op'], 18)

    def test_order_and_seed_markers(self):
        p = analysis.parser()
        args = analysis.select(p.parse_args(['--sources', 'hybrid', 'real']), p)
        self.assertEqual(analysis.labels(args), [('real', 'off'), ('real', 'on'), ('hybrid', 'off'), ('hybrid', 'on')])
        self.assertEqual(analysis.SEED_MARKERS, {42: 'o', 123: 's', 2026: 'D', 13: '^', 18: 'x'})

    def test_deficit_pp_is_masked_for_incompatible_coverage(self):
        mean = np.array([[45, 61, np.nan], [50, 72, 40], [35, 50, np.nan]], dtype=float)
        seeds = np.empty(mean.shape, dtype=object)
        seeds.fill((42, 123))
        seeds[1, 1] = (42,)
        result = analysis.deficit_matrix(mean, seeds)
        np.testing.assert_allclose(result[:, 0], [-5, 0, -15])
        self.assertTrue(np.isnan(result[:, 1:]).all())

    def test_missing_epochs_and_no_extrapolation(self):
        cards = self.sample_cards(Path('.'))
        field = analysis.CURVE_COLUMNS['map50_95']
        cards[1].history[1]['epoch'] = 3
        cards[1].history.append({'epoch': 4, field: .2})
        cards[1].epochs = 4
        aligned = analysis.epoch_frame(cards, field, percent=True)
        self.assertEqual(list(analysis.common_interval(aligned).index), [1])
        self.assertTrue(np.isnan(aligned.loc[2, cards[1].name]))
        self.assertTrue(np.isnan(aligned.loc[3, cards[0].name]))
        self.assertEqual(analysis.history_gaps(cards[1], field), [2])
        temporal = analysis.temporal_summary(aligned, cards).set_index('epoch')
        self.assertEqual(temporal.loc[4, 'mean'], 20)
        self.assertTrue(np.isnan(temporal.loc[4, 'sd']))
        self.assertEqual(temporal.loc[4, 'seeds'], '123')
        self.assertEqual(temporal.loc[2, 'status'], 'Preliminar')
        self.assertEqual(temporal.loc[4, 'status'], 'Cobertura variável')

    def test_coverage_bands_align_and_keep_numbers_off_the_curves(self):
        cards = self.sample_cards(Path('.'))
        field = analysis.CURVE_COLUMNS['map50_95']
        cards[1].history.append({'epoch': 3, field: .6})
        cards[1].epochs = 3
        parser = analysis.parser()
        args = analysis.select(parser.parse_args(['--seeds', '42', '123', '--sources', 'real',
                                                   '--augmentation', 'off']), parser)
        aligned = analysis.epoch_frame(cards, field, percent=True)
        summary = analysis.temporal_summary(aligned, cards)
        fig = analysis.learning_plot(aligned, summary, cards, 'map50_95', 'estendido', args)
        line, band = fig.axes
        self.assertEqual(line.get_xlim(), band.get_xlim())
        self.assertEqual(tuple(line.get_xlim()), (.5, 3.5))
        self.assertEqual([text.get_text() for text in band.texts], ['2', '1'])
        self.assertFalse(line.texts)
        self.assertEqual(summary.status.tolist(), ['Completa', 'Completa', 'Cobertura variável'])
        analysis.plt.close(fig)
        missing = aligned.copy()
        missing.loc[:, cards[0].name] = np.nan
        self.assertTrue(analysis.temporal_summary(missing, cards).status.eq('Preliminar').all())

    def test_heatmap_labels_use_comma_and_show_full_sample_size(self):
        grid = pd.DataFrame({'mean': [12.5], 'sd': [1.25], 'n': [5], 'seeds': [analysis.SEEDS]})
        chart, _, _ = analysis.matrix_plot(grid, [('real', 'on')], ['validation'], 'map50_95', '02.3.2', 15, 5)
        self.assertEqual(chart.axes[0].texts[0].get_text(), '12,50 ± 1,25\nn=5')
        self.assertAlmostEqual(chart.get_figwidth()/chart.get_figheight(), 16/9)
        analysis.plt.close(chart)

    def test_legacy_and_conflicts_block_the_analysis_even_if_partial(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            path = Path(tmp)
            cards = self.sample_cards(path)
            cards[0].conflicts.append('auditoria independente legada ou desconhecida')
            with patch.object(analysis.inputs, 'scan_cards', return_value=cards):
                code = analysis.main(['--allow-partial', '--pilot', '--output', str(path / 'out')])
            self.assertEqual(code, 1)
            self.assertIn('legada', stdout.getvalue())
            self.assertFalse((path / 'out').exists())

    def test_partial_export_and_reproducible_numeric_tables(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            common = ['--pilot', '--sources', 'real', '--augmentation', 'off', '--seeds', '123', '42',
                      '--output', str(path / 'out'), '--dpi', '72']
            with patch.object(analysis.inputs, 'scan_cards', return_value=self.sample_cards(path)):
                self.assertEqual(analysis.main(common), 1)
                self.assertEqual(analysis.main(common + ['--allow-partial', '--dry-run']), 0)
                self.assertFalse((path / 'out').exists())
                self.assertEqual(analysis.main(common + ['--allow-partial']), 0)
                self.assertEqual(analysis.main(common + ['--allow-partial', '--formats', 'svg']), 0)
            first, second = sorted((path / 'out').iterdir())
            index = pd.read_csv(first / 'figure_index.csv')
            self.assertEqual(len(index), 12)
            self.assertEqual(set(index.representation), {'02.1', '02.2', '02.3.1', '02.4.1'})
            for filename in index.file:
                artifact = first / filename
                self.assertGreater(artifact.stat().st_size, 0)
                if artifact.suffix == '.pdf':
                    self.assertNotIn(b'/Subtype /Image', artifact.read_bytes())
            self.assertTrue((index.loc[index.representation == '02.3.1', 'status'] == 'Preliminar').all())
            for name in ('statistical_summary.csv', 'coverage.csv', 'learning_curves_summary.csv'):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            config = json.loads((first / 'generation_config.json').read_text(encoding='utf-8'))
            self.assertEqual(config['cli']['seeds'], [42, 123])

    def test_extended_losses_deficit_and_efficiency_exports(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            cards = self.sample_cards(path)
            for card in cards:
                for row in card.history:
                    row.update({'train/box_loss': .3, 'val/box_loss': .4})
            with patch.object(analysis.inputs, 'scan_cards', return_value=cards):
                self.assertEqual(analysis.main([
                    '--representations', '02.3', '02.4', '--datasets', 'validation',
                    '--metrics', 'map50_95', 'box_loss', '--sources', 'real',
                    '--augmentation', 'off', '--seeds', '42', '123', '--formats', 'svg', '--output', str(path),
                ]), 0)
            generation, = path.iterdir()
            index = pd.read_csv(generation / 'figure_index.csv')
            self.assertEqual(set(index.representation), set(analysis.REPRESENTATIONS) - {'02.1', '02.2'})
            temporal = pd.read_csv(generation / 'learning_curves_summary.csv')
            self.assertEqual(set(temporal.period), {'comum', 'estendido', 'individual'})
            self.assertIn('train/box_loss', set(temporal.metric))

    @staticmethod
    def sample_cards(path):
        cards = []
        for seed in (42, 123):
            card = analysis.inputs.Card(path / f'generic_real_aug_off_seed{seed}', 'generic', 'real', 'off', seed)
            card.history = [
                {'epoch': epoch, **dict.fromkeys(analysis.CURVE_COLUMNS.values(), epoch / 4)}
                for epoch in (1, 2)
            ]
            card.peak = card.history[-1]
            card.epochs = 2
            card.total = 10
            cards.append(card)
        return cards


if __name__ == '__main__':
    unittest.main()
