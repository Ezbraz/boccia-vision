#!/usr/bin/env python3
"""Boccia Vision v01 — Representação 02, a partir dos artefatos experimentais."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import islice, product
from pathlib import Path
import re
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd

if __package__:
    from . import generate_model_cards as inputs
else:
    import generate_model_cards as inputs

MODES, SEEDS, AUGS = inputs.MODES, inputs.SEEDS, inputs.AUGS
SOURCES = inputs.SOURCES
DATASETS = {'validation': 'Validação', **inputs.TESTS}
PERFORMANCE = {
    'map50_95': 'mAP50–95', 'map50': 'mAP50',
    'precision_op': 'Precision operacional', 'recall_op': 'Recall operacional', 'f1_op': 'F1 operacional',
}
CONVENTIONAL = {'precision': 'Precision convencional', 'recall': 'Recall convencional'}
EFFICIENCY = {'training_time': 'Tempo total (min)', 'epoch_time': 'Tempo médio por época (s)',
              'epochs': 'Épocas executadas', 'peak_epoch': 'Época de maior mAP50–95'}
METRICS = PERFORMANCE | CONVENTIONAL | EFFICIENCY
CURVE_COLUMNS = dict(zip((*CONVENTIONAL, 'map50', 'map50_95'), inputs.TRAIN_METRICS))
OPERATING = dict(zip(('precision_op', 'recall_op', 'f1_op'), inputs.OPERATING))
BASELINE = {'map50': 'map50_baseline', 'map50_95': 'map50_95_baseline'}
REPRESENTATIONS = ('02.1', '02.2', '02.3.1', '02.3.2', '02.3.3', '02.3.4',
                   '02.4.1', '02.4.2', '02.4.3', '02.4.4', '02.4.5')
SEED_MARKERS = dict(zip(SEEDS, ('o', 's', 'D', '^', 'x')))
BLUE_NOTE = '* Test Blue: mudança de aparência, com limitação de independência espacial.'
KEY = ['mode', 'evaluation', 'source', 'augmentation', 'seed', 'metric']
PERIODS = {'02.4.1': 'comum', '02.4.2': 'estendido', '02.4.3': 'individual'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titleweight': 'bold', 'svg.fonttype': 'none',
    'pdf.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=(*MODES, 'all'), default='generic')
    p.add_argument('--sources', nargs='+', choices=tuple(SOURCES), default=tuple(SOURCES))
    p.add_argument('--augmentation', choices=(*AUGS, 'both'), default='both')
    p.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    p.add_argument('--representations', nargs='+', help='02.1 02.2 02.3 02.4 ou IDs como 02.3.4')
    p.add_argument('--metrics', nargs='+', help='Métricas: ' + ', '.join(METRICS) + '; aceita losses como box_loss.')
    p.add_argument('--datasets', nargs='+', choices=tuple(DATASETS), default=tuple(DATASETS))
    for name, default in (
        ('runs-dir', 'runs/experiment_v01'),
        ('manifest', 'data/processed/experiment_v01_seed42/split_manifest.csv'),
        ('validation-audit-dir', 'runs/confidence_audit_v01'),
        ('independent-audit-dir', 'runs/confidence_audit_independent_v01_greedy'),
        ('output', 'runs/analysis_v01'),
    ):
        p.add_argument(f'--{name}', type=Path, default=inputs.ROOT / default)
    p.add_argument('--test-summary', '--tests', dest='test_summary', type=Path,
                   default=inputs.ROOT / 'runs/evaluation_cpu_v01/summary_tests_cpu.csv',
                   help='Resumo convencional CPU para verificar a procedência dos testes.')
    p.add_argument('--validation', type=Path, help='CSV de limiares ou resumo convencional de validação para conferência.')
    p.add_argument('--input-scale', choices=('fraction', 'percent'), default='fraction',
                   help='Unidade do resumo convencional passado com --validation.')
    p.add_argument('--skip-curves', action='store_true', help='Exclui as curvas e losses da representação 02.4.')
    p.add_argument('--formats', nargs='+', choices=('png', 'pdf', 'svg'), default=('png', 'pdf', 'svg'))
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Gera só quatro figuras de mAP50–95 para inspeção.')
    return p


def select(args, p):
    for name in ('seeds', 'sources', 'formats', 'metrics', 'datasets'):
        values = getattr(args, name)
        if values is not None and len(values) != len(set(values)):
            p.error(f'--{name} contém seleções duplicadas')
    if args.dpi < 1:
        p.error('--dpi deve ser positivo')
    if args.pilot:
        if args.mode == 'all':
            p.error('--pilot requer uma taxonomia')
        args.metrics = ('map50_95',)
        args.datasets = tuple(DATASETS)
        args.representations = ('02.1', '02.2', '02.3.1', '02.4.1')
    requested = args.representations or REPRESENTATIONS
    for name in requested:
        if name not in (*REPRESENTATIONS, '02.3', '02.4'):
            p.error(f'Representação desconhecida: {name}')
    reps = [rep for rep in REPRESENTATIONS if any(rep == key or rep.startswith(key + '.') for key in requested)]
    if args.skip_curves:
        reps = [rep for rep in reps if rep not in (*PERIODS, '02.4.4')]
    args.seeds = tuple(seed for seed in SEEDS if seed in args.seeds)
    args.datasets = tuple(dataset for dataset in DATASETS if dataset in args.datasets)
    args.loss_metrics = None if args.metrics is None else tuple(key for key in args.metrics if key.endswith('_loss'))
    unknown = set(args.metrics or ()) - set(METRICS) - set(args.loss_metrics or ())
    if unknown:
        p.error(f'Métricas desconhecidas: {", ".join(sorted(unknown))}')
    args.metrics = tuple(metric for metric in METRICS if args.metrics is None or metric in args.metrics)
    for name in ('runs_dir', 'manifest', 'validation_audit_dir', 'independent_audit_dir', 'test_summary', 'output'):
        setattr(args, name, getattr(args, name).resolve())
    args.representations = reps
    return args


def labels(args):
    return [(s, a) for s in SOURCES if s in args.sources
            for a in AUGS if args.augmentation in ('both', a)]


def validation_input(args):
    if args.validation is None:
        return None, None
    rows = inputs.read_csv(args.validation)
    if rows and 'threshold_type' in rows[0]:
        inputs.check(args.input_scale == 'fraction', 'O esquema das auditorias exige frações.')
        return args.validation.resolve(), None
    return None, args.validation.resolve()


def verify_conventional(path, cards, scale):
    """Confere o resumo opcional com as linhas efetivas de results.csv."""
    fields = ('precision_at_peak', 'recall_at_peak', 'map50_at_peak', 'map50_95_peak')
    index = inputs.indexed_csv(path, ('mode', 'source', 'augmentation', 'seed'))
    for card in cards:
        key = (card.mode, card.source, card.augmentation, str(card.seed))
        if key not in index:
            continue
        card.files.add(path)
        try:
            for field, native in zip(fields, inputs.TRAIN_METRICS):
                value = inputs.number(index[key][field]) / (100 if scale == 'percent' else 1)
                inputs.check(card.peak.get(native) is not None and np.isclose(value, card.peak[native], atol=5e-6),
                             f'{field} diverge da época de referência em results.csv')
        except inputs.DATA_ERRORS as exc:
            card.conflicts.append(f'{path}: {exc}')


def observations(cards):
    for card in cards:
        base = dict(mode=card.mode, source=card.source, augmentation=card.augmentation,
                    seed=card.seed, run=card.name)
        training = {
            'training_time': None if card.total is None else card.total / 60,
            'epoch_time': None if card.total is None or not card.epochs else card.total / card.epochs,
            'epochs': card.epochs,
            'peak_epoch': card.peak.get('epoch'),
        }
        for metric, value in training.items():
            yield dict(**base, evaluation='training', metric=metric, value=value, protocol='treinamento')
        conventional = {key: card.peak.get(column) for key, column in CURVE_COLUMNS.items()}
        for dataset in DATASETS:
            row = card.validation if dataset == 'validation' else card.tests.get(dataset, {})
            for metric, value in conventional.items() if dataset == 'validation' else (
                (key, row.get(column)) for key, column in BASELINE.items()
            ):
                protocol = 'melhor época em results.csv' if dataset == 'validation' else 'baseline da auditoria corrigida'
                yield dict(**base, evaluation=dataset, metric=metric,
                           value=None if value in (None, '') else 100 * float(value), protocol=protocol)
            for metric, column in OPERATING.items():
                value = row.get(column)
                yield dict(**base, evaluation=dataset, metric=metric,
                           value=None if value in (None, '') else 100 * float(value),
                           protocol='ótimo operacional na validação' if dataset == 'validation'
                           else 'validation_optimal da auditoria corrigida')


def statistics(values):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return dict.fromkeys(('mean', 'sd', 'median', 'minimum', 'maximum', 'range', 'q1', 'q3', 'iqr'))
    q1, median, q3 = np.quantile(v, [.25, .5, .75], method='linear')
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else None, median=median,
                minimum=v.min(), maximum=v.max(), range=np.ptp(v), q1=q1, q3=q3, iqr=q3-q1)


def summarize(frame, args):
    group_keys = ['mode', 'evaluation', 'metric', 'source', 'augmentation']
    rows = []
    for key, group in frame.groupby(group_keys, sort=False):
        valid = group.set_index('seed')['value'].dropna()
        seeds = tuple(seed for seed in args.seeds if seed in valid)
        rows.append(dict(zip(group_keys, key)) | dict(
            protocol=group['protocol'].iloc[0], n=len(seeds), expected=len(args.seeds), seeds=seeds,
            status='Completa' if seeds == args.seeds else 'Preliminar', **statistics(valid.reindex(seeds).values),
        ))
    return pd.DataFrame(rows)


def summary_grid(stats, groups, datasets, metric):
    indexed = stats[stats.metric == metric].set_index(['source', 'augmentation', 'evaluation'])
    return indexed.reindex(pd.MultiIndex.from_tuples(
        [(s, a, d) for (s, a), d in product(groups, datasets)], names=indexed.index.names
    ))


def deficit_matrix(mean, seed_sets):
    """Calcula déficits apenas em colunas com a mesma cobertura observada."""
    result = np.full(mean.shape, np.nan)
    for j in range(mean.shape[1]):
        observed = np.isfinite(mean[:, j])
        comparables = {seed_sets[i, j] for i in np.flatnonzero(observed)}
        if observed.sum() > 1 and len(comparables) == 1:
            result[observed, j] = mean[observed, j] - np.max(mean[observed, j])
    return result


def epoch_frame(cards, column, *, percent=False):
    """Alinha por época registrada e deixa NaN nas lacunas e após o fim."""
    series = {
        card.name: pd.Series({row['epoch']: row.get(column) for row in card.history}, dtype=float)
        for card in cards
    }
    frame = pd.DataFrame(series)
    end = max(frame.index, default=0)
    aligned = frame.reindex(pd.RangeIndex(1, end+1, name='epoch'))
    return aligned * 100 if percent else aligned


def common_interval(frame):
    usable = frame.dropna(axis=1, how='all')
    if usable.empty:
        return frame.iloc[:0]
    valid = usable.notna().all(axis=1).to_numpy()
    gaps = np.flatnonzero(~valid)
    return frame.iloc[:gaps[0]] if len(gaps) else frame


def temporal_summary(frame, cards):
    rows = []
    for (source, aug), cohort in grouped_cards(cards):
        columns = [card.name for card in cohort]
        absent = set(frame[columns].columns[~frame[columns].notna().any()])
        ends = {card.name: recorded_end(card) for card in cohort}
        for epoch, row in frame[columns].iterrows():
            values = row.dropna()
            result = statistics(values)
            seeds = [str(card.seed) for card in cohort if card.name in values]
            missing = set(row.index[row.isna()])
            status = ('Preliminar' if any(name in absent or epoch <= ends[name] for name in missing)
                      else 'Cobertura variável' if missing else 'Completa')
            rows.append(dict(source=source, augmentation=aug, epoch=epoch,
                             n=len(seeds), expected=len(cohort), seeds=';'.join(seeds),
                             mean=result['mean'], sd=result['sd'],
                             status=status))
    return pd.DataFrame(rows, columns=['source', 'augmentation', 'epoch', 'n', 'expected', 'seeds', 'mean', 'sd', 'status'])


def grouped_cards(cards):
    for source, augmentation in product(SOURCES, AUGS):
        cohort = [card for card in cards if (card.source, card.augmentation) == (source, augmentation)]
        if cohort:
            yield (source, augmentation), cohort


def history_gaps(card, column):
    recorded = {row['epoch'] for row in card.history if row.get(column) is not None}
    return sorted(set(range(1, recorded_end(card) + 1)) - recorded)


def recorded_end(card):
    return card.epochs if card.epochs is not None else max((row['epoch'] for row in card.history), default=0)


def pt_number(value, decimals=2):
    return f'{value:.{decimals}f}'.replace('.', ',')


class PortugueseScalarFormatter(ScalarFormatter):
    def __call__(self, value, pos=None):
        return super().__call__(value, pos).replace('.', ',')

    def get_offset(self):
        return super().get_offset().replace('.', ',')


def marked(ax, x, y, seed, origin, aug, **kwargs):
    marker, color = SEED_MARKERS[seed], SOURCES[origin][1]
    ax.plot(x, y, linestyle='none', marker=marker, markersize=6, markeredgecolor=color,
            markerfacecolor=color if aug == 'on' or marker == 'x' else 'white',
            markeredgewidth=1.1, zorder=5, **kwargs)


def seed_legend(seeds):
    return [Line2D([], [], linestyle='none', marker=SEED_MARKERS[seed], color='#334155',
                   label=str(seed), markersize=5) for seed in seeds]


def aug_legend():
    return [Patch(facecolor='white', hatch='//', edgecolor='#475569', label='OFF'),
            Patch(facecolor='#475569', label='ON')]


def grid(ax, metric):
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    if metric not in EFFICIENCY:
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    else:
        ax.yaxis.set_major_formatter(PortugueseScalarFormatter())
    if metric in ('epochs', 'peak_epoch'):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def group_plot(ax, data, groups, metric, representation, seeds, *, compact=False):
    bar = representation == '02.1'
    offsets = dict(zip(seeds, np.linspace(-.17, .17, len(seeds)) if len(seeds) > 1 else [0]))
    paired = len({aug for _, aug in groups}) > 1
    positions = [i + (.42 if paired else .18) * list(SOURCES).index(s) for i, (s, _) in enumerate(groups)]
    grid(ax, metric)
    ymax = 100 if metric not in EFFICIENCY else max(
        (v['value'].max() + (v['value'].std() if len(v) > 1 else 0)
         for s, a in groups if len(v := data[(data.source == s) & (data.augmentation == a)].dropna(subset=['value']))),
        default=1,
    ) * 1.30
    ax.set_ylim(0, max(ymax, 1))
    for x, (s, a) in zip(positions, groups):
        group = data[(data.source == s) & (data.augmentation == a)].dropna(subset=['value'])
        color = SOURCES[s][1]
        v = group.value.to_numpy()
        fill = color if a == 'on' else 'white'
        if len(v) and bar:
            summary = statistics(v)
            ax.bar(x, summary['mean'], width=.69, color=fill, edgecolor=color, alpha=.68 if a == 'on' else 1,
                   hatch='//' if a == 'off' else None, yerr=summary['sd'], capsize=3,
                   error_kw={'linewidth': 1}, zorder=2)
            # Reserve the lower edge for the numeric label when the value is near the ceiling.
            y = min(ymax * .84, max(ymax * .09, summary['mean'] - ymax * .13))
            ax.text(x, y, pt_number(summary['mean']), ha='center', va='center', fontsize=8 if compact else 10,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.86, pad=1), zorder=6)
        elif len(v):
            ax.boxplot([v], positions=[x], widths=.61, patch_artist=True, showfliers=False, whis=1.5,
                       manage_ticks=False, boxprops=dict(facecolor=fill, alpha=.56, edgecolor=color,
                       hatch='//' if a == 'off' else None), medianprops=dict(color='#0F172A', linewidth=1.4))
        for point in group.itertuples():
            marked(ax, x+offsets[point.seed], point.value, point.seed, s, a)
        ax.text(x, 1.015, f'n={len(v)}' + ('*' if len(v) != len(seeds) else ''),
                transform=ax.get_xaxis_transform(), ha='center', fontsize=8 if compact else 10)
    ax.set_xticks(positions, [f'{SOURCES[s][0]}\n{a.upper()}' for s, a in groups], fontsize=8 if compact else 10)
    ax.set_xlim(min(positions)-.60, max(positions)+.60)


def matrix_plot(grid_data, groups, datasets, metric, rep, variance_limit, expected):
    shape = (len(groups), len(datasets))
    mean = grid_data['mean'].to_numpy(dtype=float).reshape(shape)
    sd = grid_data['sd'].to_numpy(dtype=float).reshape(shape)
    sizes = grid_data['n'].to_numpy(dtype=int).reshape(shape)
    seeds = grid_data['seeds'].to_numpy().reshape(shape)
    delta = deficit_matrix(mean, seeds)
    arrays = {'02.3.1': (mean, 'viridis', 0, 100, 'Média (%)'),
              '02.3.2': (mean, 'viridis', 0, 100, 'Média (%)'),
              '02.3.3': (-delta, 'Blues', 0, 100, 'Déficit (pp)'),
              '02.3.4': (sd, 'YlOrBr', 0, variance_limit, 'DP amostral (pp)')}
    matrix, cmap_name, low, high, unit = arrays[rep]
    cmap = plt.colormaps[cmap_name].with_extremes(bad='#E2E8F0')
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
    im = ax.pcolormesh(np.arange(shape[1]+1)-.5, np.arange(shape[0]+1)-.5, np.ma.masked_invalid(matrix),
                       cmap=cmap, vmin=low, vmax=high, shading='flat')
    ax.invert_yaxis()
    for i, j in np.ndindex(shape):
        value = matrix[i, j]
        annotation = '—'
        if np.isfinite(value):
            annotation = pt_number(delta[i,j] if rep == '02.3.3' else value)
            if rep == '02.3.2':
                annotation += f' ± {pt_number(sd[i,j])}' if np.isfinite(sd[i,j]) else ' ± —'
            if rep == '02.3.3' and value == 0:
                ax.add_patch(Rectangle((j-.49, i-.49), .98, .98, fill=False, lw=2, ec='#0D9488'))
        annotation += f'\nn={sizes[i,j]}' + (f'/{expected}' if sizes[i, j] != expected else '')
        brightness = np.dot(cmap(im.norm(value))[:3], [.21, .71, .08]) if np.isfinite(value) else 1
        ax.text(j, i, annotation, color='white' if brightness < .48 else '#0F172A',
                ha='center', va='center', fontsize=11)
    ax.set_xticks(range(len(datasets)), [DATASETS[d] for d in datasets])
    ax.set_yticks(range(len(groups)), [f'{SOURCES[s][0]} {a.upper()}' for s, a in groups])
    if 'validation' in datasets and len(datasets) > 1:
        ax.axvline(datasets.index('validation')+.5, lw=2, color='white')
    colorbar = fig.colorbar(im, ax=ax, label=unit, shrink=.82, format=PortugueseScalarFormatter())
    colorbar.solids.set_rasterized(False)
    title = {'02.3.1': 'Desempenho médio', '02.3.2': 'Média ± desvio-padrão',
             '02.3.3': 'Diferença para a melhor média', '02.3.4': 'Variabilidade entre sementes'}[rep]
    notes = ['Comparação suprimida onde conjuntos de sementes diferem.' if rep == '02.3.3' else '',
             BLUE_NOTE if 'test_blue' in datasets else '']
    ax.set_xlabel('\n'.join(note for note in notes if note), fontsize=9)
    return fig, f'{title} — {METRICS[metric]}', delta


def mean_line(ax, group, color, aug, *, label, linestyle=None):
    if group.empty:
        return
    x, y, sd = (group[key].to_numpy(dtype=float) for key in ('epoch', 'mean', 'sd'))
    style = linestyle or ('-' if aug == 'on' else '--')
    ax.plot(x, y, color=color, lw=2, linestyle=style, label=label)
    ax.fill_between(x, y-sd, y+sd, color=color, alpha=.14, linewidth=0)


def coverage_bands(ax, summary, aug, sources, epochs, expected):
    for position, source in enumerate(sources):
        color = SOURCES[source][1]
        group = summary[(summary.source == source) & (summary.augmentation == aug)]
        counts = group.set_index('epoch').n.reindex(epochs, fill_value=0).to_numpy()
        # Positions in both axes refer to the center of the registered epoch.
        bounds = np.r_[0, np.flatnonzero(np.diff(counts))+1, len(counts)]
        for start, stop in zip(bounds, bounds[1:]):
            if stop == start:
                continue
            n = counts[start]
            width = stop-start
            left = epochs[start]-.5
            alpha = .18 + .82*n/expected if n else 1
            ax.broken_barh([(left, width)], (position-.37, .74),
                           facecolors=color if n else '#E2E8F0', alpha=alpha, linewidth=0)
            if width >= max(1, len(epochs)*.05):
                luminance = np.dot(to_rgb(color), [.2126, .7152, .0722])*alpha + 1-alpha
                ax.text(left+width/2, position, str(n), ha='center', va='center', fontsize=9,
                        color='white' if n and luminance < .48 else '#0F172A')
    ax.set_yticks(range(len(sources)), [SOURCES[s][0] for s in sources], fontsize=9)
    ax.set_ylim(len(sources)-.5, -.5)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Época registrada', fontsize=10)
    if len(epochs):
        ax.set_xlim(epochs[0]-.5, epochs[-1]+.5)


def learning_plot(frame, summary, cards, metric, period, args):
    augs = [a for a in AUGS if args.augmentation in ('both', a)]
    individual = period == 'individual'
    columns = [s for s in SOURCES if s in args.sources] if individual else [None]
    rows, cols = (len(augs), len(columns)) if individual else (1, len(augs))
    extended = period == 'estendido'
    if extended:
        fig = plt.figure(figsize=(12.8, 7.2), layout='constrained')
        grids = fig.add_gridspec(2, len(augs), height_ratios=(5, 1.3))
        top = []
        for j in range(len(augs)):
            top.append(fig.add_subplot(grids[0, j], sharey=top[0] if top else None))
        axes = np.array([top])
        strips = [fig.add_subplot(grids[1, j], sharex=ax) for j, ax in enumerate(top)]
    else:
        fig, axes = plt.subplots(rows, cols, figsize=(12.8, 7.2), squeeze=False, sharex=True, sharey=True,
                                 layout='constrained')
    for j, aug in enumerate(augs):
        for i, source in enumerate(columns):
            ax = axes[j, i] if individual else axes[0, j]
            ax.set_title(f'{SOURCES[source][0]} · {aug.upper()}' if source else f'Augmentation {aug.upper()}')
            for (s, a), cohort in grouped_cards(cards):
                if a != aug or source not in (None, s):
                    continue
                color = SOURCES[s][1]
                group = summary[(summary.source == s) & (summary.augmentation == a)]
                if individual:
                    for card in cohort:
                        series = frame[card.name]
                        valid = series.dropna()
                        if valid.empty:
                            continue
                        marker = SEED_MARKERS[card.seed]
                        ending = f'e{card.epochs}' if card.epochs is not None else f'último dado e{valid.index[-1]}'
                        ax.plot(series.index, series, color=color, lw=.8, alpha=.42, marker=marker,
                                markevery=max(1, len(frame)//8), ms=3,
                                markerfacecolor='white' if aug == 'off' else color,
                                label=f'{card.seed} · {ending}')
                        marked(ax, valid.index[-1], valid.iloc[-1], card.seed, s, a, alpha=.64)
                mean_line(ax, group, color, a, label='Média' if individual else SOURCES[s][0])
            grid(ax, metric)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc='best', fontsize=8.5 if individual else 10)
            if frame.empty:
                ax.text(.5, .5, 'Sem intervalo comum', ha='center', transform=ax.transAxes)
            if extended:
                ax.tick_params(axis='x', labelbottom=False)
                coverage_bands(strips[j], summary, aug, [s for s in SOURCES if s in args.sources],
                               frame.index, len(args.seeds))
    if not extended:
        fig.supxlabel('Época registrada')
    fig.supylabel(METRICS[metric])
    return fig


def losses_plot(summaries, aug, losses):
    fig, axes = plt.subplots(1, len(losses), figsize=(12.8, 7.2), squeeze=False,
                             layout='constrained', sharex=True)
    for ax, loss in zip(axes[0], losses):
        for split, style in [('train', '-'), ('val', '--')]:
            data = summaries.get(f'{split}/{loss}')
            if data is None:
                continue
            for source, group in data[data.augmentation == aug].groupby('source', sort=False):
                mean_line(ax, group, SOURCES[source][1], aug,
                          label=f'{SOURCES[source][0]} · ' + ('treino' if split == 'train' else 'validação'),
                          linestyle=style)
        ax.set_title(loss)
        ax.yaxis.set_major_formatter(PortugueseScalarFormatter())
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9)
    fig.supxlabel('Época registrada')
    fig.supylabel('Loss · unidade original')
    return fig


def efficiency_plot(data, metric, args):
    fig, ax = plt.subplots(figsize=(9.6, 5.4), layout='constrained')
    paired = data[data.metric.isin((metric, 'map50_95')) & data.evaluation.isin(('training', 'validation'))]
    paired = paired.pivot(index=['source', 'augmentation', 'seed'], columns='metric', values='value').dropna()
    for (source, aug, seed), row in paired.iterrows():
        marked(ax, row[metric], row['map50_95'], seed, source, aug)
        if seed == 18:
            # A cruz não possui preenchimento. O anel diferencia OFF neste gráfico.
            if aug == 'off':
                ax.scatter(row[metric], row['map50_95'], s=75, facecolors='none',
                           edgecolors=SOURCES[source][1], lw=.65, zorder=4)
    grid(ax, 'map50_95')
    ax.set_xlabel(EFFICIENCY[metric])
    ax.xaxis.set_major_formatter(PortugueseScalarFormatter())
    ax.set_ylabel('mAP50–95 · melhor época')
    origins = [Patch(color=SOURCES[s][1], label=SOURCES[s][0]) for s in SOURCES if s in args.sources]
    aug_keys = [Line2D([], [], color='#475569', marker='o', linestyle='none', markerfacecolor=fill, label=key)
                for key, fill in [('OFF', 'white'), ('ON', '#475569')]]
    ax.legend(handles=origins + aug_keys + seed_legend(args.seeds), ncols=5, fontsize=8, loc='lower right')
    return fig, len(paired)


def hardware(card):
    path = card.path / 'logs/train.log'
    if not path.is_file():
        return None
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in islice(stream, 30):
            if match := re.search(r'^GPU:\s*(.+)$', line):
                card.files.add(path)
                return match[1].strip()
    return None


class Figures:
    def __init__(self, out, args, mode):
        self.out, self.args, self.mode = out, args, mode
        self.index = []

    def save(self, fig, folder, name, *, title, rep, metric, dataset, n, expected, note='',
             priority=False, preliminary=False, coverage_label=''):
        mode_dir = self.out / self.mode
        status = 'Preliminar' if n != expected or preliminary else coverage_label or 'Completa'
        heading = f'{self.mode.title()} · {title}'
        if status != 'Completa':
            heading += f'  |  {status}'
        fig.suptitle(heading, fontweight='bold', fontsize=13, color='#0F172A')
        if note:
            fig.supxlabel(note, fontsize=8, color='#475569')
        for extension in self.args.formats:
            path = mode_dir / folder / f'{name}.{extension}'
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=self.args.dpi)
            record = dict(file=path.relative_to(self.out).as_posix(), representation=rep, metric=metric,
                          dataset=dataset, mode=self.mode, n=n, expected=expected, status=status, notes=note)
            self.index.append(record)
            if priority and not self.args.pilot:
                copy = mode_dir / 'presentation' / (('preliminar_' if status == 'Preliminar' else '')
                                                    + folder[:5] + '_' + path.name)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, copy)
                self.index.append(record | {'file': copy.relative_to(self.out).as_posix()})
        plt.close(fig)


def requested_pairs(args):
    """Return metric/dataset cells required for the chosen figures."""
    pairs = set()
    for rep in args.representations:
        if rep in ('02.1', '02.2') or rep.startswith('02.3.'):
            datasets = ('validation',) if args.pilot and rep in ('02.1', '02.2') else args.datasets
            metrics = PERFORMANCE if rep != '02.1' else PERFORMANCE | CONVENTIONAL
            for dataset, metric in product(datasets, args.metrics):
                if metric in metrics and (metric not in CONVENTIONAL or dataset == 'validation'):
                    pairs.add((dataset, metric))
        if rep == '02.1':
            pairs.update(('training', metric) for metric in args.metrics if metric in EFFICIENCY)
        if rep == '02.4.5':
            for metric in ('training_time', 'epochs'):
                if metric in args.metrics or 'map50_95' in args.metrics:
                    pairs.update((('training', metric), ('validation', 'map50_95')))
            pairs.update(('training', metric) for metric in args.metrics if metric in EFFICIENCY)
    return pairs


def loss_columns(cards, requested):
    return sorted({key for card in cards for record in card.history for key in record if key.endswith('_loss')
                   and (requested is None or key in requested or key.split('/')[1] in requested)})


def group_figures(writer, frame, args):
    groups = labels(args)
    expected = len(groups)*len(args.seeds)
    for rep, folder in [('02.1', '02_01_mean_std'), ('02.2', '02_02_boxplots')]:
        if rep not in args.representations:
            continue
        kind = 'Média ± desvio-padrão amostral' if rep == '02.1' else 'Boxplot e sementes'
        datasets = ('validation',) if args.pilot else args.datasets
        if rep == '02.1':
            datasets = (*datasets, 'training')
        for dataset in datasets:
            metrics = [metric for metric in args.metrics if (dataset == 'training' and metric in EFFICIENCY)
                       or (dataset != 'training' and (metric in PERFORMANCE or
                           rep == '02.1' and dataset == 'validation' and metric in CONVENTIONAL))]
            pretty_dataset = 'Treinamento' if dataset == 'training' else DATASETS[dataset]
            panel_metrics = [metric for metric in metrics if metric in PERFORMANCE]
            panels = not args.pilot and len(panel_metrics) > 1
            eval_data = frame[frame.evaluation == dataset]
            if panels:
                small = len(panel_metrics) <= 3
                rows, columns = (1, len(panel_metrics)) if small else (2, 3)
                panel, axes = plt.subplots(rows, columns, figsize=(12.8, 7.2), layout='constrained')
                for ax in axes.flat[len(panel_metrics):]:
                    ax.set_axis_off()
                handles = aug_legend() + seed_legend(args.seeds)
                if small:
                    panel.legend(handles=handles, loc='outside lower center', ncols=len(handles),
                                 title='Augmentation e sementes', frameon=False, fontsize=11)
                else:
                    axes.flat[-1].legend(handles=handles, loc='center', title='Augmentation e sementes',
                                         ncols=2, frameon=False, fontsize=11)
            note = BLUE_NOTE if dataset == 'test_blue' else ''
            for metric in metrics:
                data = eval_data[eval_data.metric == metric]
                fig, ax = plt.subplots(figsize=(9.6, 5.4), layout='constrained')
                group_plot(ax, data, groups, metric, rep, args.seeds)
                ax.set_ylabel(METRICS[metric])
                ax.legend(handles=aug_legend() + seed_legend(args.seeds), ncols=7,
                          loc='upper center', bbox_to_anchor=(.5, -.16), frameon=False, fontsize=8)
                writer.save(fig, folder, f'{dataset}_{metric}', title=f'{pretty_dataset} — {kind}',
                            rep=rep, dataset=dataset, metric=metric, n=int(data.value.count()), expected=expected,
                            note=note, priority=dataset == 'validation' and metric == 'map50_95')
                if panels and metric in panel_metrics:
                    ax = axes.flat[panel_metrics.index(metric)]
                    group_plot(ax, data, groups, metric, rep, args.seeds, compact=True)
                    ax.set_title(METRICS[metric], fontsize=10, pad=15)
            if panels:
                writer.save(panel, folder, f'{dataset}_painel', title=f'{pretty_dataset} — {kind}', rep=rep,
                            metric=';'.join(panel_metrics), dataset=dataset, expected=expected*len(panel_metrics),
                            n=int(eval_data[eval_data.metric.isin(panel_metrics)].value.count()), note=note,
                            priority=dataset == 'validation' and rep == '02.1')


def heatmaps(writer, stats, args, variance_limit):
    groups = labels(args)
    expected = len(groups)*len(args.seeds)*len(args.datasets)
    folder = '02_03_heatmaps'
    for metric in (metric for metric in args.metrics if metric in PERFORMANCE):
        data = summary_grid(stats, groups, args.datasets, metric)
        for rep in (rep for rep in args.representations if rep.startswith('02.3.')):
            fig, title, deficits = matrix_plot(data, groups, args.datasets, metric, rep, variance_limit, len(args.seeds))
            if rep == '02.3.3':
                matrix = deficits
            else:
                field = 'sd' if rep == '02.3.4' else 'mean'
                matrix = data[field].to_numpy(dtype=float).reshape(len(groups), len(args.datasets))
            table = pd.DataFrame(matrix, columns=args.datasets,
                                 index=[f'{s}_{a}' for s, a in groups])
            table.to_csv(writer.out / writer.mode / 'tables' / f'{rep}_{metric}_matrix.csv', float_format='%.2f',
                         index_label='configuration')
            if rep == '02.3.2':
                shape = (len(groups), len(args.datasets))
                for field in ('sd', 'n'):
                    pd.DataFrame(data[field].to_numpy().reshape(shape), index=table.index, columns=table.columns).to_csv(
                        writer.out / writer.mode / 'tables' / f'{rep}_{metric}_{field}.csv',
                        float_format='%.2f', index_label='configuration',
                    )
            note = ('Validação: melhor época. Testes: mAP do baseline corrigido.' if metric in BASELINE
                    else 'Validação: limiar selecionado na validação. Testes: validation_optimal corrigido.')
            inapplicable = (rep == '02.3.3' and len(groups) > 1 and not np.isfinite(matrix).all())
            writer.save(fig, folder, f'{rep.replace(".", "_")}_{metric}', title=title, rep=rep,
                        metric=metric, dataset=';'.join(args.datasets), n=int(data.n.sum()), expected=expected,
                        note=note, preliminary=inapplicable,
                        priority=(rep == '02.3.1' and metric in ('map50_95', 'f1_op'))
                        or (rep == '02.3.4' and metric == 'map50_95'))


def learning_figures(writer, cards, frame, args):
    periods = [rep for rep in args.representations if rep in PERIODS]
    folder = '02_04_learning_curves'
    exported = []
    for metric, column in CURVE_COLUMNS.items():
        if metric not in args.metrics or not periods:
            continue
        aligned = epoch_frame(cards, column, percent=True)
        common = common_interval(aligned)
        available = int(aligned.notna().any().sum())
        gaps = any(history_gaps(card, column) for card in cards)
        for rep in periods:
            period = PERIODS[rep]
            interval = common if period == 'comum' else aligned
            summary = temporal_summary(interval, cards)
            exported.append(summary.assign(metric=metric, period=period, mode=writer.mode))
            fig = learning_plot(interval, summary, cards, metric, period, args)
            note = ('Época registrada · intervalo inicial comum · média ± DP amostral' if period == 'comum' else
                    'Média ± DP amostral · faixas mostram sementes ativas por origem e época' if period == 'estendido' else
                    'Época registrada · média ± DP amostral · final registrado na legenda')
            if gaps:
                note += ' · há lacunas nos registros'
            variable_coverage = period != 'comum' and (summary.n < summary.expected).any()
            coverage_label = ('Cobertura variável' if period == 'estendido' else 'Épocas efetivamente executadas')
            writer.save(fig, folder, f'{period}_{metric}', title=f'Curvas de {METRICS[metric]}', note=note,
                        rep=rep, metric=metric, dataset='validation', n=available, expected=len(cards),
                        preliminary=gaps or interval.empty,
                        coverage_label=coverage_label if variable_coverage else '',
                        priority=period == 'comum' and metric == 'map50_95')
    if '02.4.4' in args.representations:
        columns = loss_columns(cards, args.loss_metrics)
        summaries = {col: temporal_summary(epoch_frame(cards, col), cards) for col in columns}
        for col, summary in summaries.items():
            exported.append(summary.assign(metric=col, period='estendido', mode=writer.mode))
        if columns:
            losses = sorted({col.split('/')[1] for col in columns})
            for aug in AUGS:
                cohort = [card for card in cards if card.augmentation == aug]
                if not cohort:
                    continue
                fig = losses_plot(summaries, aug, losses)
                count = sum(any(row.get(col) is not None for row in card.history) for card in cohort for col in columns)
                gaps = any(history_gaps(card, col) for card in cohort for col in columns)
                variable = any((data.loc[data.augmentation == aug, 'status'] == 'Cobertura variável').any()
                               for data in summaries.values())
                writer.save(fig, folder, f'losses_{aug}', title=f'Losses · augmentation {aug.upper()}',
                            rep='02.4.4', metric=';'.join(columns), dataset='training;validation', n=count,
                            expected=len(cohort)*len(columns),
                            note='Época registrada · linha contínua: treino · tracejada: validação'
                            + (' · há lacunas nos registros' if gaps else ''),
                            preliminary=gaps, coverage_label='Épocas efetivamente executadas' if variable else '')
    if '02.4.5' in args.representations:
        gpus = {gpu for card in cards if (gpu := hardware(card))}
        note = ('GPU registrada: ' + ', '.join(sorted(gpus))) if gpus else 'GPU sem registro'
        note += ' · Tempos dependem das condições de execução.'
        if '02.1' not in args.representations:
            for metric in args.metrics:
                if metric not in EFFICIENCY:
                    continue
                data = frame[(frame.evaluation == 'training') & (frame.metric == metric)]
                fig, ax = plt.subplots(figsize=(9.6, 5.4), layout='constrained')
                group_plot(ax, data, labels(args), metric, '02.1', args.seeds)
                ax.set_ylabel(METRICS[metric])
                ax.legend(handles=aug_legend() + seed_legend(args.seeds), ncols=7, frameon=False,
                          loc='upper center', bbox_to_anchor=(.5, -.16), fontsize=8)
                writer.save(fig, folder, metric, title='Eficiência computacional', rep='02.4.5',
                            metric=metric, dataset='training', n=int(data.value.count()), expected=len(cards), note=note)
        for metric in ('training_time', 'epochs'):
            if metric not in args.metrics and 'map50_95' not in args.metrics:
                continue
            fig, n = efficiency_plot(frame, metric, args)
            writer.save(fig, folder, f'{metric}_versus_map50_95', title='Custo computacional × desempenho',
                        rep='02.4.5', metric=f'{metric};map50_95', dataset='training;validation', n=n,
                        expected=len(cards), note=note, priority=metric == 'training_time')
    return exported


def temporal_issues(cards, args):
    enabled = any(rep in PERIODS for rep in args.representations)
    columns = [column for metric, column in CURVE_COLUMNS.items() if enabled and metric in args.metrics]
    if '02.4.4' in args.representations and args.loss_metrics != ():
        losses = loss_columns(cards, args.loss_metrics)
        columns.extend(losses)
        if not losses:
            yield dict(run='*', metric='losses', issue='Nenhuma loss registrada')
    for card, column in product(cards, columns):
        if not any(row.get(column) is not None for row in card.history):
            yield dict(run=card.name, metric=column, issue='Série ausente')
        elif gaps := history_gaps(card, column):
            yield dict(run=card.name, metric=column, issue='Épocas ausentes: ' + ';'.join(map(str, gaps)))


def paired_tables(frame, out):
    """Preserva a comparação pareada ON − OFF da análise v01."""
    key = ['mode', 'evaluation', 'source', 'seed', 'metric']
    pairs = frame[frame.evaluation != 'training'].pivot(index=key, columns='augmentation', values='value')
    pairs = pairs.reindex(columns=AUGS).dropna().reset_index()
    pairs['delta_pp'] = pairs['on'] - pairs['off']
    pairs.to_csv(out / 'paired_augmentation_by_seed.csv', index=False, float_format='%.2f')
    pairs.groupby(['mode', 'evaluation', 'source', 'metric'], sort=False)['delta_pp'].agg(
        n='count', mean_pp='mean', sd_pp='std', median_pp='median',
    ).to_csv(out / 'paired_augmentation_summary.csv', float_format='%.2f')


def export_tables(out, selected, stats, curve_tables, figures, missing, temporal, args):
    def write(name, frame):
        frame.to_csv(out / f'{name}.csv', index=False, float_format='%.2f')

    coverage = selected[KEY + ['run', 'protocol', 'value']].copy()
    group_keys = ['mode', 'evaluation', 'metric', 'source', 'augmentation']
    coverage = coverage.merge(stats[group_keys + ['status']], on=group_keys, how='left', sort=False)
    coverage['availability'] = np.where(coverage.value.notna(), 'Disponível', 'Ausente')
    write('coverage', coverage.drop(columns='value'))
    issues = pd.DataFrame(temporal, columns=['run', 'metric', 'issue'])
    missing = missing[KEY + ['run']].assign(issue='Métrica indisponível')
    write('missing_results', pd.concat([missing, issues], ignore_index=True))
    formatted = stats.assign(seeds=stats.seeds.map(lambda s: ';'.join(map(str, s))))
    write('statistical_summary', formatted)
    columns = ['mode', 'metric', 'period', 'source', 'augmentation', 'epoch', 'mean', 'sd', 'n', 'expected', 'seeds', 'status']
    write('learning_curves_summary', pd.concat(curve_tables, ignore_index=True).reindex(columns=columns)
          if curve_tables else pd.DataFrame(columns=columns))
    index_columns = ['file', 'representation', 'metric', 'dataset', 'mode', 'n', 'expected', 'status', 'notes']
    write('figure_index', pd.DataFrame(figures, columns=index_columns))
    for mode in selected['mode'].unique():
        directory = out / mode / 'tables'
        formatted[formatted['mode'] == mode].to_csv(directory / 'statistical_summary.csv',
                                                   index=False, float_format='%.2f')
        subset = selected[selected['mode'] == mode]
        subset.to_csv(directory / 'normalized_results.csv', index=False, float_format='%.2f')
        paired_tables(subset, directory)


def provenance(cards):
    by_run = {}
    file_hashes = {}
    for card in cards:
        val = card.validation
        gpu = hardware(card)
        for path in sorted(card.files):
            if path.is_file():
                file_hashes[str(path)] = inputs.sha(path)
        by_run[card.name] = dict(
            files=sorted(map(str, card.files)), gpu=gpu, peak_epoch=card.peak.get('epoch'),
            training_configuration=card.settings, epochs_completed=card.epochs,
            weights_sha256=card.weights_hash, manifest_sha256=card.manifest_hash,
            missing=card.missing, notes=card.notes,
            validation_fingerprint=val.get('validation_fingerprint'), validation_optimal_conf=val.get('optimal_conf'),
            f1_curve_peak=val.get('f1_curve_peak'), tests={
                test: {key: row.get(key) for key in ('test_sha256', 'validation_fingerprint', 'matching_algorithm',
                                                     'imgsz', 'match_iou', 'nms_iou', 'max_det', 'ultralytics')}
                for test, row in card.tests.items()
            },
        )
    return dict(file_sha256=file_hashes, runs=by_run)


def readme(out, args):
    (out / 'README.md').write_text(
        '# Boccia Vision — Representação 02\n\n'
        'Cada observação corresponde a um treinamento. Percentuais em escala de 0 a 100. '
        'Diferenças e desvios de percentuais em pontos percentuais. Desvio-padrão amostral '
        '(ddof=1), indefinido para n < 2. A dispersão descreve as sementes. Quartis por '
        'interpolação linear (NumPy, método linear). Whiskers limitados a 1,5 × IQR.\n\n'
        'Validação convencional usa a primeira época de maior mAP50–95 em results.csv. '
        'A auditoria operacional usa o checkpoint cujo hash foi verificado. Sua identidade '
        'com a época de referência depende de registro explícito da época do checkpoint. '
        'O pico suavizado de F1 seleciona a confiança. O F1 operacional vem das contagens de '
        'cada treinamento e sua média usa os valores individuais. Nos testes, o mAP vem '
        'do baseline da auditoria corrigida e os valores operacionais vêm de validation_optimal. '
        'O resumo CPU é referência de procedência. Validação e testes têm conjuntos e protocolos distintos.\n\n'
        f'{BLUE_NOTE}\n\n'
        'Preliminar indica cobertura incompleta no recorte, lacunas temporais ou comparação '
        'indisponível. Cobertura variável indica durações registradas diferentes, mantendo os dados '
        'das épocas efetivamente executadas. Déficits são calculados quando as médias observadas têm os mesmos '
        'conjuntos de sementes. O intervalo comum começa na época 1 e termina antes da primeira '
        'época incompleta entre as séries disponíveis. A versão estendida informa a cobertura '
        'em cada época na tabela e exibe a cobertura em faixas alinhadas às épocas e separadas por origem. '
        'Tempos são os acumulados em '
        'results.csv. Condições de execução podem limitar comparações de tempo. '
        'A quantidade de épocas executadas é descritiva. As losses mantêm as unidades registradas.\n\n'
        f'Sementes selecionadas: {", ".join(map(str, args.seeds))}. Consulte coverage.csv, '
        'figure_index.csv e data_provenance.json para rastreabilidade.\n', encoding='utf-8',
    )


def main(argv=None):
    p = parser()
    args = select(p.parse_args(argv), p)
    inputs.sha.cache_clear()
    threshold_csv, conventional_csv = validation_input(args)
    cards = inputs.scan_cards(args, allow_epoch_gaps=True, validation_csv=threshold_csv, include_assets=False)
    if conventional_csv:
        verify_conventional(conventional_csv, cards, args.input_scale)
    conflicts = [{'run': c.name, 'error': msg} for c in cards for msg in c.conflicts]
    frame = pd.DataFrame(observations(cards))
    # Keep the curves tied to the selected evaluation scope.
    if 'validation' not in args.datasets:
        args.representations = [rep for rep in args.representations if rep not in PERIODS]
    pairs = requested_pairs(args)
    selected = frame[[pair in pairs for pair in zip(frame.evaluation, frame.metric)]].copy()
    temporal = list(temporal_issues(cards, args))
    stats = summarize(frame, args)
    missing = selected[selected.value.isna()]
    print(f'{len(cards)} treinamentos selecionados · {len(conflicts)} conflito(s)')
    for error in conflicts:
        print(f"CONFLITO {error['run']}: {error['error']}")
    for (mode, dataset, metric), chunk in selected.groupby(['mode', 'evaluation', 'metric'], sort=False):
        print(f'{mode} / {dataset} / {metric}: {chunk.value.count()}/{len(chunk)}')
    for issue in temporal:
        print(f"PENDENTE {issue['run']} / {issue['metric']}: {issue['issue']}")
    if conflicts or ((not missing.empty or temporal) and not args.allow_partial):
        print('Geração interrompida. Cobertura incompleta requer --allow-partial. Conflitos exigem revisão das fontes.')
        return 1
    if args.dry_run:
        print('Dry-run concluído. Nenhum arquivo gerado.')
        return 0

    stamp = datetime.now(timezone.utc)
    out = args.output / stamp.strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    figures, curve_tables = [], []
    variance = stats[stats.metric.isin(PERFORMANCE) & stats.evaluation.isin(args.datasets)].sd.dropna()
    variance_limit = max(5, np.ceil(variance.max()/5)*5) if not variance.empty else 5
    print(f'Saída: {out}', flush=True)
    for mode in MODES:
        cohort = [card for card in cards if card.mode == mode]
        if not cohort:
            continue
        (out / mode / 'tables').mkdir(parents=True)
        (out / mode / 'presentation').mkdir()
        writer = Figures(out, args, mode)
        data = frame[frame['mode'] == mode]
        try:
            group_figures(writer, data, args)
            heatmaps(writer, stats[stats['mode'] == mode], args, variance_limit)
            curve_tables.extend(learning_figures(writer, cohort, data, args))
        except (OSError, ValueError, RuntimeError) as exc:
            inputs.out_json(out / 'errors.json', [{'mode': mode, 'error': str(exc)}])
            raise
        figures.extend(writer.index)
    statistics_selected = stats[[pair in pairs for pair in zip(stats.evaluation, stats.metric)]].copy()
    export_tables(out, selected, statistics_selected, curve_tables, figures, missing, temporal, args)
    inputs.out_json(out / 'generation_config.json', dict(
        cli=vars(args), generated=stamp.isoformat(), generation_id=out.name, matching_algorithm=inputs.MATCHING,
        software=dict(python=sys.version.split()[0], matplotlib=matplotlib.__version__, numpy=np.__version__,
                      pandas=pd.__version__), sd_ddof=1, quartiles='linear', variation_scale_pp=float(variance_limit),
    ))
    inputs.out_json(out / 'data_provenance.json', provenance(cards))
    inputs.out_json(out / 'errors.json', [])
    readme(out, args)
    print(f'{len(figures)} arquivos de figura indexados.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (*inputs.DATA_ERRORS, pd.errors.ParserError) as exc:
        sys.exit(f'ERRO: {exc}')
