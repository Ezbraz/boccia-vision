from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from scripts import generate_dataset_analysis_v01 as analysis


class DatasetAnalysisTests(unittest.TestCase):
    def test_spatial_normalizations_and_subsample_summary(self):
        first = np.array([[0., 2.], [.5, 0.]])
        second = np.array([[0., .25], [4., np.nan]])
        scale = analysis.spatial_lognorm({'a': first, 'b': second})
        self.assertEqual((scale.vmin, scale.vmax), (.25, 4))
        self.assertTrue(np.ma.getmaskarray(scale(first))[0,0])
        self.assertAlmostEqual(analysis.positive_image_percent(first, 2.5).sum(), 100)
        self.assertTrue(np.isnan(analysis.positive_image_percent(first, 0)).all())
        summary = analysis.summarize_subsamples([
            dict(dataset='val', n=20, seed=seed, entropy=seed/100, occupied_pct=2)
            for seed in range(42,52)
        ]).iloc[0]
        self.assertEqual(summary.repetitions, 10)
        self.assertAlmostEqual(summary.entropy_mean, .465)
        self.assertAlmostEqual(summary.entropy_sd, np.std(np.arange(42,52)/100, ddof=1))
        self.assertEqual(analysis.pt_number(12.45), '12,45')

    def test_mosaic_layout_and_crop_coordinates(self):
        filename = 'synthetic_very_long_original_image_name_1234.jpg'
        caption = analysis.abbreviated_filename(filename)
        self.assertLessEqual(len(caption), 28)
        self.assertTrue(caption.endswith('1234.jpg'))
        self.assertEqual(analysis.abbreviated_filename('🇵🇹 exemplo.jpg'), 'PT exemplo.jpg')
        fig, axes = analysis.mosaic_panel(5)
        self.assertEqual(len(axes), 5)
        self.assertEqual(tuple(axes[-1].get_subplotspec().colspan), tuple(range(6,12)))
        analysis.plt.close(fig)
        self.assertEqual(analysis.crop_bounds(.01,.99,.01,.02,100,100), (0,67,33,100))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / 'processed'
        self.out = self.root / 'out'
        self.manifest = self.root / 'split.csv'
        self.rows = []
        for index, (domain, role, flags, boxes) in enumerate([
            ('real', 'pool', (1, 0, 1), [(9, .25, .25, .2, .2), (4, .65, .65, .1, .2)]),
            ('synthetic', 'pool', (0, 1, 1), []),
            ('real', 'val', (0, 0, 0), [(1, .50, .75, .3, .3)]),
        ]):
            name = f'photo{index}.png'
            path = self.root / name
            Image.new('RGB', (100, 50), (index*30, index*20, index*10)).save(path)
            row = dict(domain=domain, role=role, output_name=name, file_name=name, path=name, group=f'g{index}',
                       source_group='source', actual_width=100, actual_height=50, annotations=len(boxes),
                       file_sha256=analysis.digest(path), **dict(zip(tuple(analysis.DATASETS)[:3], map(str, flags))))
            self.rows.append(row)
            for dataset in analysis.membership(row):
                origins = ('real', 'synthetic', 'hybrid') if dataset == 'val' else (dataset[6:],)
                split = 'val' if dataset == 'val' else 'train'
                for origin in origins:
                    for mode in ('generic', 'color'):
                        base = self.data / mode / origin
                        images = base / 'images' / split
                        labels = base / 'labels' / split
                        images.mkdir(parents=True, exist_ok=True)
                        labels.mkdir(parents=True, exist_ok=True)
                        (images / name).write_bytes(path.read_bytes())
                        lines = [(0, *box[1:]) if mode == 'generic' else box for box in boxes]
                        (labels / f'photo{index}.txt').write_text(
                            ''.join(' '.join(map(str, line))+'\n' for line in lines), encoding='utf-8')
                        names = {1: 'blue_ball', 4: 'white_ball', 9: 'red_ball'} if mode == 'color' else {0: 'ball'}
                        (base / 'data.yaml').write_text(yaml.safe_dump({'train': 'images/train', 'val': 'images/val',
                                                                       'names': names}), encoding='utf-8')
        with self.manifest.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.cli = ['--manifest', str(self.manifest), '--data-root', str(self.data), '--original-root', str(self.root),
                    '--output', str(self.out), '--datasets', 'train_real', 'train_synthetic', 'train_hybrid', 'val',
                    '--no-reference-check', '--grid-size', '8', '--dpi', '65']

    def test_selection_counts_hybrid_and_color_ids(self):
        args = analysis.parse_args(self.cli)
        inventory = analysis.scan(args)
        images, boxes, summary, coverage = analysis.tables(inventory, args.datasets)
        self.assertEqual(inventory.issues, [])
        self.assertEqual(len(inventory.photos), 3)
        self.assertTrue(coverage.generic.all() and coverage.color.all())
        hybrid = summary.set_index('dataset').loc['train_hybrid']
        self.assertEqual((hybrid.images, hybrid.instances, hybrid.real, hybrid.synthetic, hybrid.negatives), (2, 2, 1, 1, 1))
        self.assertEqual(len(images), 5)
        classes = analysis.classes(images, boxes, args.datasets).set_index(['dataset', 'ball_class'])
        self.assertEqual(classes.loc[('train_hybrid', 'jack'), 'instance_pct'], 50)
        self.assertEqual(classes.loc[('train_hybrid', 'red'), 'images_with_class'], 1)
        self.assertEqual(classes.loc[('val', 'blue'), 'instances'], 1)

    def test_statistics_frequencies_and_ecdf(self):
        values = [0, 1, 5, 6, 10, 51]
        description = analysis.describe(values)
        self.assertAlmostEqual(description['sd'], np.std(values, ddof=1))
        self.assertEqual(description['median'], 5.5)
        counts, pct = analysis.frequencies(values, analysis.DENSITY_EDGES)
        np.testing.assert_array_equal(counts, [1, 2, 2, 0, 0, 0, 0, 1])
        self.assertAlmostEqual(pct.sum(), 100)
        x, y = analysis.ecdf([0, 0, 2])
        np.testing.assert_allclose(x, [0, 0, 2])
        np.testing.assert_allclose(y, [0, 200/3, 100])

    def test_spatial_boundaries_weights_and_entropy(self):
        data = pd.DataFrame(dict(x=[0., .5, 1.], y=[1., .5, 0.], image=['a', 'a', 'b']))
        counts, pct, weights = analysis.spatial_grid(data, 2)
        np.testing.assert_array_equal(counts, [[0, 1], [1, 1]])
        np.testing.assert_allclose(weights, [[0, 1], [.5, .5]])
        self.assertEqual(weights.sum(), 2)
        self.assertAlmostEqual(pct.sum(), 100)
        entropy, occupied = analysis.spatial_indicators(counts)
        self.assertAlmostEqual(entropy, np.log(3)/np.log(4))
        self.assertEqual(occupied, 75)
        self.assertTrue(np.isnan(analysis.spatial_grid(data.iloc[:0], 2)[1]).all())

    def test_box_conversion_resizing_and_threshold_edges(self):
        frame = pd.DataFrame(dict(w=[.20], h=[.30], width=[150], height=[100]))
        converted = analysis.bbox_dimensions(frame, ['original', 640], 'long-side')
        self.assertEqual(tuple(converted.width_px), (30, 128))
        self.assertAlmostEqual(converted.height_px.iloc[1], 128.1)
        self.assertAlmostEqual(converted.equivalent_px.iloc[0], 30)
        self.assertEqual(analysis.resize_geometry(150, 100, 640, 'long-side'), (640, 427, 0, 106))
        self.assertEqual(analysis.resize_geometry(150, 100, 640, 'letterbox-no-upscale'), (150, 100, 245, 270))
        counts, _ = analysis.frequencies([3.99, 4, 8, 16, 32, 64], analysis.SIZE_EDGES)
        np.testing.assert_array_equal(counts, [1]*6)

    def test_invalid_and_missing_files(self):
        txt = self.root/'invalid.txt'
        for text in ('9 .5 .5 0 .1', '9 .99 .5 .1 .1', '7 .5 .5 .1 .1',
                     '9 .5 .5 .1 .1\n9 .5 .5 .1 .1'):
            with self.subTest(text=text):
                txt.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    analysis.read_boxes(txt, {9: 'red'})
        txt.write_text('', encoding='utf-8')
        self.assertEqual(analysis.read_boxes(txt, {9: 'red'}), [])
        (self.data/'color/real/labels/train/photo0.txt').unlink()
        args = analysis.parse_args(self.cli)
        inventory = analysis.scan(args)
        self.assertTrue(any(issue['category'] == 'anotação color' for issue in inventory.issues))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(self.cli + ['--dry-run']), 1)
            self.assertEqual(analysis.main(self.cli + ['--allow-partial', '--dry-run']), 0)
        self.assertFalse(self.out.exists())

    def test_visual_properties_and_reproducible_selection(self):
        black, lab = analysis.visual_properties(np.zeros((16, 30, 3), dtype=np.uint8))
        self.assertEqual((black['l_mean'], black['s_mean'], black['colorfulness'], black['edge_pct']), (0, 0, 0, 0))
        self.assertEqual(black['dark_pct'], 100)
        self.assertEqual(lab.shape[1], 512)
        options = analysis.parse_args(self.cli)
        inventory = analysis.scan(options)
        images, boxes, _, _ = analysis.tables(inventory, options.datasets)
        visual, _ = analysis.visual_data(inventory, images, 42)
        dims = analysis.bbox_dimensions(boxes, ['original'], 'long-side')
        a = analysis.mosaic_selection(visual, dims, 42)
        self.assertEqual(a, analysis.mosaic_selection(visual.iloc[::-1], dims, 42))
        self.assertIn('Seleção intencional', a['diversidade_visual'][0])

    def test_pilot_export_and_no_dry_run_writes(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(self.cli + ['--pilot', '--dry-run']), 0)
            self.assertFalse(self.out.exists())
            self.assertEqual(analysis.main(self.cli + ['--pilot']), 0)
        generation, = self.out.iterdir()
        figures = pd.read_csv(generation/'figure_index.csv', dtype={'representation': str})
        self.assertEqual(len(figures), 15)
        self.assertEqual(set(figures.representation), set(analysis.REPS))
        for path in figures.file:
            output = generation / path
            self.assertGreater(output.stat().st_size, 0)
            if output.suffix == '.pdf':
                self.assertNotIn(b'/Subtype /Image', output.read_bytes())

    def test_pca_fit_uses_only_training(self):
        vectors = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [100., 90., 80.]])
        mask = [True, True, True, False]
        projection, variance = analysis.pca_coordinates(vectors, mask)
        self.assertEqual(projection.shape, (4, 2))
        np.testing.assert_allclose(projection[:3].mean(axis=0), [0., 0.], atol=1e-10)
        self.assertAlmostEqual(variance.sum(), 1)

    def test_full_mosaics_palette_and_presentation(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(self.cli + ['--representations', '03.5', '--formats', 'svg']), 0)
        generation, = self.out.iterdir()
        index = pd.read_csv(generation/'figure_index.csv')
        self.assertTrue(index.file.str.contains('amostra_aleatoria_01_original').any())
        self.assertTrue(index.file.str.contains('amostra_aleatoria_01_caixas').any())
        palette = pd.read_csv(generation/'tables'/'palette_centers.csv')
        self.assertEqual(len(palette), 8)
        self.assertTrue((palette.fit_images_per_domain == 1).all())
        self.assertTrue((generation/'presentation'/'03_5_ambientes_sinteticos_01_original.svg').exists())

    def test_complete_spatial_and_bbox_variants(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(self.cli + [
                '--representations', '03.1', '03.2', '03.3', '03.4', '--formats', 'svg',
            ]), 0)
        generation, = self.out.iterdir()
        index = pd.read_csv(generation/'figure_index.csv')
        for key in ('grade_3x3_weighted', 'centros_jack', 'limiares_640_960', 'dimensao_mediana', 'boxplot_ecdf'):
            self.assertTrue(index.file.str.contains(key).any(), key)
        limits = pd.read_csv(generation/'tables'/'bbox_thresholds.csv')
        self.assertEqual(set(limits.measure), {'equivalent_px', 'shortest_px'})


if __name__ == '__main__':
    unittest.main()
