#!/usr/bin/env python3
"""Boccia Vision v01 — caracterização descritiva dos datasets congelados."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from textwrap import fill
import unicodedata

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'experiments/v01/boccia_v01_split_seed42.csv'
DATA_ROOT = ROOT / 'data/processed/experiment_v01_seed42'
DATASETS = {
    'train_real': ('Treino Real', '#2563EB'), 'train_synthetic': ('Treino Synthetic', '#D97706'),
    'train_hybrid': ('Treino Hybrid', '#0D9488'), 'val': ('Validação', '#64748B'),
    'test_real': ('Test Real', '#1D4ED8'), 'test_p1p2': ('Test P1P2', '#60A5FA'),
    'test_synthetic': ('Test Synthetic', '#B45309'), 'test_blue': ('Test Blue*', '#E8A23B'),
}
DOMAINS = {'real': ('Real', '#2563EB'), 'synthetic': ('Synthetic', '#D97706')}
CLASS_NAMES = {'red': ('Red', '#DC2626'), 'blue': ('Blue', '#2563EB'), 'jack': ('Jack', '#FFFFFF')}
ALIASES = {'red_ball': 'red', 'blue_ball': 'blue', 'white_ball': 'jack', 'jack': 'jack',
           'red': 'red', 'blue': 'blue', 'ball': 'ball'}
REFERENCES = dict(zip(DATASETS, ((240, 2004, 8.35, 9, 17), (240, 4916, 20.48, 22, 38),
    (240, 3466, 14.44, 13, 38), (125, 1006, 8.05, 8, 13), (123, 711, 5.78, 6, 13),
    (113, 763, 6.75, 6, 15), (49, 1809, 36.92, 35, 73), (60, 1166, 19.43, 13.5, 38))))
REPS = dict(zip(('03.1', '03.2', '03.3', '03.4', '03.5'), (
    '03_01_composition', '03_02_density', '03_03_spatial_distribution', '03_04_bbox_dimensions',
    '03_05_visual_diversity',
)))
DENSITY_EDGES = [0, 1, 6, 11, 21, 31, 41, 51, np.inf]
DENSITY_NAMES = ['0', '1–5', '6–10', '11–20', '21–30', '31–40', '41–50', '>50']
SIZE_EDGES = [0, 4, 8, 16, 32, 64, np.inf]
SIZE_NAMES = ['<4', '4–<8', '8–<16', '16–<32', '32–<64', '≥64']
VISUAL = {'l_mean': 'Luminosidade média L*', 'l_sd': 'DP de L*', 'l_p05': 'P5 de L*', 'l_p50': 'Mediana de L*',
          'l_p95': 'P95 de L*', 'dark_pct': 'Pixels escuros (%)', 'light_pct': 'Pixels claros (%)',
          's_mean': 'Saturação média HSV (%)', 'l_entropy': 'Entropia de L* (bits)',
          'edge_pct': 'Pixels de borda (%)', 'lap_var': 'Variância do Laplaciano (níveis²)',
          'colorfulness': 'Colorfulness (RGB 0–255)'}
BLUE_NOTE = '* Test Blue avalia mudança de aparência com limitação de independência espacial.'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe(values):
    values = np.asarray(values, dtype=float)
    percentiles = (1, 5, 25, 50, 75, 95, 99)
    fields = ('mean', 'sd', 'median', 'min', 'max', 'range', 'q1', 'q3', 'iqr')
    if not len(values):
        return dict(n=0, **dict.fromkeys((*fields, *(f'p{i:02}' for i in percentiles))))
    p = np.percentile(values, percentiles, method='linear')
    return dict(n=len(values), mean=values.mean(), sd=values.std(ddof=1) if len(values) > 1 else None,
                median=p[3], min=values.min(), max=values.max(), range=np.ptp(values), q1=p[2], q3=p[4],
                iqr=p[4]-p[2], **{f'p{i:02}': v for i, v in zip(percentiles, p)})


def frequencies(values, edges):
    counts = np.histogram(values, bins=edges)[0]
    return counts, counts * (100 / counts.sum()) if counts.sum() else np.full(len(counts), np.nan)


def ecdf(values):
    x, counts = np.unique(values, return_counts=True)
    if not len(x):
        return x, x
    return np.r_[x[0], x], np.r_[0, 100 * np.cumsum(counts) / len(values)]


def membership(row):
    flags = [row[key] for key in tuple(DATASETS)[:3]]
    require(set(flags) <= {'0', '1'}, 'Indicador de seleção inválido')
    require(row['domain'] in DOMAINS and row['role'] in ('pool', *tuple(DATASETS)[3:]),
            'Domínio ou papel desconhecido')
    if row['role'] != 'pool':
        require('1' not in flags, 'Imagem de avaliação selecionada para treino')
        return [row['role']]
    real, synthetic, hybrid = (flag == '1' for flag in flags)
    require(not (real and row['domain'] != 'real') and not (synthetic and row['domain'] != 'synthetic'),
            'Domínio incompatível com marcador de treino')
    require(not hybrid or real or synthetic, 'Hybrid contém imagem fora de Real/Synthetic')
    return [key for key, flag in zip(DATASETS, flags) if flag == '1']


def names_yaml(path, mode, split):
    config = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    key = 'test' if split.startswith('test_') else split
    require(str(config[key]).replace('\\', '/') == f'images/{split}', 'Caminho de split no YAML incompatível')
    raw = config['names']
    names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k): v for k, v in raw.items()}
    semantic = {idx: ALIASES[name.strip().lower()] for idx, name in names.items()}
    expected = set(CLASS_NAMES) if mode == 'color' else {'ball'}
    require(set(semantic.values()) == expected and len(semantic) == len(expected),
            'Taxonomia declarada incompatível')
    return semantic, names


def read_boxes(path, names):
    boxes, seen = [], set()
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        cells = line.split()
        require(len(cells) == 5, f'Linha {line_no}: esperado ID e quatro coordenadas')
        cls = int(cells[0])
        coords = tuple(map(float, cells[1:]))
        x, y, w, h = coords
        eps = 1e-6  # tolerância da preparação v01 para cantos de caixas arredondadas
        require(cls in names, f'Linha {line_no}: classe {cls} ausente no YAML')
        require(all(math.isfinite(v) and 0 <= v <= 1 for v in coords) and min(w, h) > 0 and
                x-w/2 >= -eps and x+w/2 <= 1+eps and y-h/2 >= -eps and y+h/2 <= 1+eps,
                f'Linha {line_no}: caixa inválida ou fora da imagem')
        require((cls, *coords) not in seen, f'Linha {line_no}: anotação duplicada')
        seen.add((cls, *coords))
        boxes.append((line_no, cls, *coords))
    return boxes


@dataclass
class Photo:
    row: dict
    path: Path
    width: int
    height: int
    fingerprint: str
    measured: dict = field(default_factory=dict)


@dataclass
class Inventory:
    photos: dict = field(default_factory=dict)
    entries: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    files: dict = field(default_factory=dict)

    def issue(self, dataset, image, category, detail, severity='erro'):
        self.issues.append(dict(dataset=dataset, image=image, category=category, detail=str(detail),
                                severity=severity))

    def hash(self, path):
        if path not in self.files:
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat.st_ino else path
            self.files[path] = cached_digest(key, path)
        return self.files[path]


_FILE_IDENTITIES = {}


def cached_digest(key, path):
    if key not in _FILE_IDENTITIES:
        _FILE_IDENTITIES[key] = digest(path)
    return _FILE_IDENTITIES[key]


DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, cv2.error)


def copy_locations(args, dataset, mode):
    if dataset.startswith('train_'):
        return [(args.data_root / mode / dataset.removeprefix('train_'), 'train')]
    return [(args.data_root / mode / domain, dataset) for domain in ('hybrid', 'real', 'synthetic')]


def load_copy(inventory, path, split, mode, expected):
    config = path / (f'{split}.yaml' if split.startswith('test_') else 'data.yaml')
    inventory.hash(config)
    names, declared = names_yaml(config, mode, split)
    images, labels = path / 'images' / split, path / 'labels' / split
    require(images.is_dir() and labels.is_dir(), f'Pasta de {split} ausente em {path}')
    actual_images = {p.name for p in images.iterdir() if p.suffix.lower() in
                     {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}}
    actual_labels = {p.name for p in labels.glob('*.txt')}
    for kind, actual, reference in (('imagem', actual_images, expected),
                                    ('anotação', actual_labels, {Path(p).stem+'.txt' for p in expected})):
        for extra in sorted(actual-reference):
            inventory.issue(split, extra, 'arquivo extra', f'{kind} em {path}')
    return images, labels, names, declared


def original_path(args, row):
    return args.original_root / Path(row['path'].replace('\\', '/'))


def scan(args):
    _FILE_IDENTITIES.clear()
    inventory = Inventory()
    inventory.hash(args.manifest)
    processed = args.data_root / 'split_manifest.csv'
    if processed.is_file() and inventory.hash(processed) != inventory.hash(args.manifest):
        inventory.issue('*', '', 'manifesto', 'O manifesto materializado difere da referência fornecida.')
    protocol = args.data_root / 'protocol.json'
    if protocol.is_file():
        inventory.hash(protocol)
    plan = {dataset: [] for dataset in args.datasets}
    rows = pd.read_csv(args.manifest, dtype=str, keep_default_na=False).to_dict('records')
    ids = Counter(row['output_name'] for row in rows)
    path_counts = Counter(row['path'] for row in rows)
    hash_counts = Counter(row.get('file_sha256') for row in rows if row.get('file_sha256'))
    for row in rows:
        name = row['output_name']
        try:
            require(name and name == Path(name).name and ids[name] == path_counts[row['path']] == 1,
                    'Identificador ou caminho duplicado/inválido')
            require(not row.get('file_sha256') or hash_counts[row['file_sha256']] == 1,
                    'SHA-256 duplicado entre imagens do manifesto')
            require(row.get('status', 'ok') == 'ok', 'Manifesto sinaliza imagem indisponível')
            for dataset in membership(row):
                if dataset in plan:
                    plan[dataset].append(row)
        except DATA_ERRORS as exc:
            inventory.issue('*', name, 'manifesto', exc)
    modes = ('generic', 'color') if args.annotation_mode == 'both' else (args.annotation_mode,)
    for dataset, wanted in plan.items():
        expected = {r['output_name'] for r in wanted}
        copies = {mode: [] for mode in modes}
        for mode in modes:
            for path, split in copy_locations(args, dataset, mode):
                try:
                    copies[mode].append(load_copy(inventory, path, split, mode, expected))
                except DATA_ERRORS as exc:
                    inventory.issue(dataset, '', f'estrutura {mode}', exc)
        for row in wanted:
            name = row['output_name']
            record = dict(dataset=dataset, image=name, expected=int(row['annotations']), photo=None, boxes={})
            inventory.entries.append(record)
            try:
                if name not in inventory.photos:
                    path = original_path(args, row)
                    fingerprint = inventory.hash(path)
                    require(not row.get('file_sha256') or fingerprint == row['file_sha256'], 'SHA da imagem original diverge')
                    with Image.open(path) as image:
                        w, h = image.size
                        image.load()
                    require((w, h) == (int(row['actual_width']), int(row['actual_height'])),
                            f'Dimensões originais divergem: {w} × {h}')
                    inventory.photos[name] = Photo(row, path, w, h, fingerprint)
                photo = inventory.photos[name]
                record['photo'] = photo
            except DATA_ERRORS as exc:
                inventory.issue(dataset, name, 'imagem original', exc)
                continue
            for mode in modes:
                parsed = []
                for images, labels, names, declared in copies[mode]:
                    try:
                        require(inventory.hash(images / name) == photo.fingerprint, 'SHA da cópia da imagem diverge')
                        path = labels / (Path(name).stem+'.txt')
                        inventory.hash(path)
                        boxes = read_boxes(path, names)
                        require(len(boxes) == record['expected'], f'{len(boxes)} caixas, manifesto registra {record["expected"]}')
                        parsed.append([dict(annotation_id=line, class_id=cls, original_class=declared[cls],
                                            ball_class=names[cls], x=x, y=y, w=w, h=h)
                                       for line, cls, x, y, w, h in boxes])
                    except DATA_ERRORS as exc:
                        inventory.issue(dataset, name, f'anotação {mode}', f'{labels}: {exc}')
                if parsed and all(signature(boxes) == signature(parsed[0]) for boxes in parsed):
                    record['boxes'][mode] = parsed[0]
                elif parsed:
                    inventory.issue(dataset, name, f'cópias {mode}', 'As anotações materializadas divergem')
            if len(record['boxes']) == 2 and signature(record['boxes']['color'], False) != signature(record['boxes']['generic'], False):
                inventory.issue(dataset, name, 'taxonomias', 'As geometrias Generic e Color divergem')
                record['boxes'].clear()
    return inventory


def signature(boxes, with_class=True):
    return sorted(tuple(b[k] for k in ('x', 'y', 'w', 'h')) + ((b['ball_class'],) if with_class else ())
                  for b in boxes)


def tables(inventory, datasets):
    images, boxes, coverage = [], [], []
    previous = {}
    conflicts = set()
    for record in inventory.entries:
        dataset, name, photo = (record[k] for k in ('dataset', 'image', 'photo'))
        modes = record['boxes']
        for mode, annotations in modes.items():
            key = (name, mode)
            sig = signature(annotations)
            if key in previous and sig != previous[key]:
                inventory.issue(dataset, name, 'sobreposição', f'Caixas {mode} divergem entre conjuntos')
                conflicts.add(key)
            previous[key] = sig
    for record in inventory.entries:
        dataset, name, photo = (record[k] for k in ('dataset', 'image', 'photo'))
        modes = {mode: values for mode, values in record['boxes'].items() if (name, mode) not in conflicts}
        mode = 'color' if 'color' in modes else 'generic'
        coverage.append(dict(dataset=dataset, image=name, expected_instances=record['expected'],
                             image_verified=photo is not None, generic='generic' in modes, color='color' in modes,
                             geometry=mode in modes))
        if photo is None or mode not in modes:
            continue
        annotations = modes[mode]
        identity = dict(dataset=dataset, image=name, group=photo.row['group'],
                        source_group=photo.row['source_group'], domain=photo.row['domain'])
        images.append(dict(**identity, instances=len(annotations), width=photo.width, height=photo.height,
                           original_name=photo.row.get('original_name'), color='color' in modes, annotation_mode=mode))
        boxes.extend(dict(**identity, width=photo.width, height=photo.height, annotation_mode=mode, **box)
                     for box in annotations)
    image_cols = 'dataset image group source_group domain instances width height original_name color annotation_mode'.split()
    box_cols = 'dataset image group source_group domain width height annotation_mode annotation_id class_id original_class ball_class x y w h'.split()
    data = pd.DataFrame(images, columns=image_cols)
    instances = pd.DataFrame(boxes, columns=box_cols)
    summaries = []
    for dataset in datasets:
        group = data[data.dataset == dataset]
        counts = group.domain.value_counts()
        summaries.append(dict(dataset=dataset, images=len(group), instances=int(group.instances.sum()),
                              instances_per_image=group.instances.mean(), real=int(counts.get('real', 0)),
                              synthetic=int(counts.get('synthetic', 0)), negatives=int(group.instances.eq(0).sum())))
    return data, instances, pd.DataFrame(summaries), pd.DataFrame(coverage, columns=[
        'dataset', 'image', 'expected_instances', 'image_verified', 'generic', 'color', 'geometry',
    ])


def check_references(inventory, images, summary, datasets):
    for row in summary.itertuples():
        observed = images.loc[images.dataset == row.dataset, 'instances']
        if not len(observed):
            inventory.issue(row.dataset, '', 'referência v01', 'Nenhuma imagem verificada')
            continue
        values = (row.images, row.instances, round(float(row.instances_per_image), 2),
                  float(observed.median()), int(observed.max()))
        if values != REFERENCES[row.dataset]:
            inventory.issue(row.dataset, '', 'referência v01', f'Calculado {values}; referência {REFERENCES[row.dataset]} '
                            '(imagens, instâncias, média, mediana, máximo)')
        by_domain = {'train_hybrid': (120, 120), 'val': (53, 72)}
        if row.dataset in by_domain and (row.real, row.synthetic) != by_domain[row.dataset]:
            inventory.issue(row.dataset, '', 'composição v01', f'Calculado {(row.real, row.synthetic)}; '
                            f'referência {by_domain[row.dataset]} (Real, Synthetic)')
    tests = set(DATASETS) - set(list(DATASETS)[:4])
    if tests <= set(datasets):
        result = summary[summary.dataset.isin(tests)]
        observed = (int(result.images.sum()), int(result.instances.sum()))
        if observed != (345, 4449):
            inventory.issue('*', '', 'referência de testes v01', f'Calculado {observed}; referência (345, 4449)')


def classes(images, boxes, datasets):
    rows = []
    for dataset in datasets:
        color_images = images[(images.dataset == dataset) & images.color.astype(bool)]
        selected = boxes[(boxes.dataset == dataset) & (boxes.annotation_mode == 'color')]
        for name in CLASS_NAMES:
            matching = selected[selected.ball_class == name]
            rows.append(dict(dataset=dataset, ball_class=name, images_with_class=matching.image.nunique() if len(color_images) else None,
                             images_color=len(color_images), instances=len(matching) if len(color_images) else None,
                             instance_pct=100*len(matching)/len(selected) if len(selected) else None))
    return pd.DataFrame(rows)


def spatial_grid(boxes, n):
    x, y = (boxes[k].to_numpy(dtype=float) for k in ('x', 'y'))
    w = (1 / boxes.groupby('image')['image'].transform('size')).to_numpy(dtype=float)
    ij = (np.minimum((y*n).astype(int), n-1), np.minimum((x*n).astype(int), n-1))
    counts, weighted = np.zeros((n, n), dtype=int), np.zeros((n, n))
    np.add.at(counts, ij, 1)
    np.add.at(weighted, ij, w)
    relative = counts * (100/len(boxes)) if len(boxes) else np.full_like(weighted, np.nan)
    return counts, relative, weighted


def spatial_indicators(counts):
    if not counts.sum():
        return None, None
    nonzero = counts[counts > 0] / counts.sum()
    return -np.sum(nonzero * np.log(nonzero))/np.log(counts.size), 100 * len(nonzero)/counts.size


def resize_geometry(w, h, size, policy):
    if size == 'original':
        return w, h, 0, 0
    r = size / max(w, h)
    if policy == 'long-side':
        wr, hr = min(math.ceil(w*r), size), min(math.ceil(h*r), size)
    else:
        r = min(r, 1)
        wr, hr = max(1, round(w*r)), max(1, round(h*r))
    return wr, hr, round((size-wr)/2-.1), round((size-hr)/2-.1)


def bbox_dimensions(boxes, resolutions, policy):
    parts = []
    for size in resolutions:
        copy = boxes.copy()
        geometry = [resize_geometry(w, h, size, policy) for w, h in zip(copy.width, copy.height)]
        resized_w, resized_h, pad_x, pad_y = np.asarray(geometry, dtype=float).reshape(-1, 4).T
        copy = copy.assign(resolution=str(size), content_width=resized_w, content_height=resized_h,
                           padding_left=pad_x, padding_top=pad_y)
        copy['width_px'], copy['height_px'] = copy.w*resized_w, copy.h*resized_h
        copy['area_px2'] = copy.width_px*copy.height_px
        copy['equivalent_px'] = np.sqrt(copy.area_px2.astype(float))
        copy['shortest_px'] = np.minimum(copy.width_px, copy.height_px)
        copy['aspect_ratio'] = copy.w*copy.width/(copy.h*copy.height)
        copy['area_relative'] = copy.w*copy.h
        parts.append(copy)
    return pd.concat(parts, ignore_index=True)


def open_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def visual_properties(rgb):
    h, w = rgb.shape[:2]
    r = 512 / max(h, w)
    rgb = cv2.resize(rgb, (max(1, round(w*r)), max(1, round(h*r))),
                     interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    floats = rgb.astype(np.float32)/255
    lab = cv2.cvtColor(floats, cv2.COLOR_RGB2Lab)
    light = lab[..., 0]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    saturation = cv2.cvtColor(floats, cv2.COLOR_RGB2HSV)[..., 1]
    hist = np.histogram(light, bins=100, range=(0, 100))[0]
    prob = hist[hist > 0] / hist.sum()
    red, green, blue = np.moveaxis(rgb.astype(np.float32), -1, 0)
    rg, yb = red-green, (red+green)/2-blue
    p05, p50, p95 = np.percentile(light, [5, 50, 95])
    metrics = dict(l_mean=light.mean(), l_sd=light.std(), l_p05=p05, l_p50=p50, l_p95=p95,
                   dark_pct=100*np.mean(light < 20), light_pct=100*np.mean(light > 80),
                   s_mean=100*saturation.mean(), l_entropy=-np.sum(prob*np.log2(prob)),
                   edge_pct=100*np.mean(cv2.Canny(gray, 100, 200, L2gradient=True) > 0),
                   lap_var=cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var(),
                   colorfulness=np.hypot(rg.std(), yb.std())+.3*np.hypot(rg.mean(), yb.mean()))
    return metrics, lab


def visual_data(inventory, images, seed):
    rng = np.random.default_rng(seed)
    samples = {}
    for name in sorted(images.image.unique()):
        photo = inventory.photos[name]
        photo.measured, lab = visual_properties(open_rgb(photo.path))
        pixels = lab.reshape(-1, 3)
        samples[name] = pixels[rng.choice(len(pixels), 512, replace=len(pixels)<512)]
    columns = ['image', *VISUAL]
    values = pd.DataFrame([dict(image=name, **inventory.photos[name].measured) for name in samples], columns=columns)
    return images.merge(values, on='image', how='left'), samples


def palette(images, samples, seed):
    pools = [sorted(images.loc[images.dataset == f'train_{domain}', 'image'].unique()) for domain in DOMAINS]
    n = min(40, *(len(pool) for pool in pools))
    if not n:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    fit = [name for pool in pools for name in rng.choice(pool, n, replace=False)]
    train = np.vstack([samples[name] for name in fit]).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(train, 8, None, (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 60, .05),
                               3, cv2.KMEANS_PP_CENTERS)
    centers = centers[np.argsort(centers[:, 0], kind='stable')]
    rgb = cv2.cvtColor(centers[None], cv2.COLOR_Lab2RGB)[0]
    keys = pd.DataFrame(np.c_[centers, rgb], columns=['L', 'a', 'b', 'R', 'G', 'B'])
    keys['cluster'], keys['fit_images_per_domain'], keys['seed'] = range(8), n, seed
    keys['fit_images'] = ';'.join(fit)
    rows = []
    for name, values in samples.items():
        cluster = ((values[:, None] - centers[None])**2).sum(2).argmin(axis=1)
        for label, count in enumerate(np.bincount(cluster, minlength=8)):
            rows.append(dict(image=name, cluster=label, count=count, pct=100*count/len(values)))
    assignments = images[['image', 'dataset']].merge(pd.DataFrame(rows), on='image')
    return keys, assignments


class Output:
    def __init__(self, root, args, coverage, partial):
        self.root, self.args, self.coverage, self.partial = root, args, coverage, partial
        self.index = []

    def csv(self, name, rows):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        frame.to_csv(self.root / 'tables' / f'{name}.csv', index=False, float_format='%.8g')

    def figure(self, fig, rep, name, title, *, tables, priority=False, datasets=None, raster=False):
        datasets = self.args.datasets if datasets is None else datasets
        scope = self.coverage[self.coverage.dataset.isin(datasets)] if len(self.coverage) else self.coverage
        status = 'Parcial' if self.partial else 'Completa'
        fig.suptitle(title + (' · Parcial' if self.partial else ''), fontsize=16, fontweight='bold')
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(PortugueseScalarFormatter())
        for fmt in self.args.formats:
            target = self.root / REPS[rep] / f'{name}.{fmt}'
            fig.savefig(target, dpi=self.args.dpi)
            self.index.append(dict(file=target.relative_to(self.root).as_posix(), representation=rep,
                                   status=status, datasets=';'.join(datasets), geometry=int(scope.geometry.sum())
                                   if len(scope) else 0, expected=len(scope), sources=';'.join(tables),
                                   raster_content=raster))
            if priority and not self.args.pilot:
                shutil.copyfile(target, self.root / 'presentation' / f'{rep.replace(".", "_")}_{target.name}')
        plt.close(fig)


def panel(n, cols=4):
    cols = max(1, min(n, cols))
    rows = max(1, math.ceil(n/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12.8, 7.2), layout='constrained', squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_axis_off()
    return fig, list(axes.flat[:n])


def pt_number(value, decimals=2):
    return f'{value:.{decimals}f}'.replace('.', ',')


class PortugueseScalarFormatter(ScalarFormatter):
    def __call__(self, value, pos=None):
        return super().__call__(value, pos).replace('.', ',')

    def get_offset(self):
        return super().get_offset().replace('.', ',')


BUDGET_NOTE = ('Treino: mesmo orçamento de imagens por cenário, com totais diferentes de instâncias anotadas.\n'
               'O Hybrid reutiliza imagens dos conjuntos de treino Real e Synthetic.')


def budget_note(summary):
    training = summary[summary.dataset.str.startswith('train_')]
    if len(training) == 3 and training.images.nunique() == 1 and training.instances.nunique() > 1:
        return BUDGET_NOTE
    return ('Orçamentos de imagens e instâncias calculados separadamente por conjunto.\n'
            'O Hybrid reutiliza imagens dos conjuntos de treino Real e Synthetic.')


def methodology(out, summary):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 7.2), layout='constrained',
                             gridspec_kw={'width_ratios': [1, .9, 1.24]})
    section = [('Cenários de treinamento', summary.dataset.str.startswith('train_')),
               ('Validação compartilhada', summary.dataset.eq('val')),
               ('Conjuntos de teste', summary.dataset.str.startswith('test_'))]
    for ax, (title, mask) in zip(axes, section):
        ax.set_axis_off()
        ax.set_title(title, fontweight='bold', loc='left')
        for i, row in enumerate(summary.loc[mask].itertuples()):
            name, color = DATASETS[row.dataset]
            y = .88 - .205*i
            ax.add_patch(Rectangle((.01, y-.135), .96, .165, facecolor='#F1F5F9', ec='none'))
            ax.plot([.02, .02], [y-.125, y+.020], lw=4, color=color)
            ax.text(.06, y-.005, name, color=color, fontweight='bold', fontsize=12)
            ax.text(.06, y-.054, f'{row.images} imagens · {row.instances} instâncias', fontsize=10)
            ax.text(.06, y-.100, f'{row.real} Real · {row.synthetic} Synthetic', fontsize=9, color='#475569')
        ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.supxlabel(budget_note(summary) + ('\n' + BLUE_NOTE if 'test_blue' in out.args.datasets else ''), fontsize=10)
    out.figure(fig, '03.1', 'estrutura_experimental', 'Estrutura dos datasets v01', tables=['dataset_summary'], priority=True)


def composition(out, summary, sources, class_data):
    methodology(out, summary)
    if out.args.pilot and not out.args.revision_pilot:
        return
    colors = [DATASETS[k][1] for k in summary.dataset]
    names = [DATASETS[k][0] for k in summary.dataset]
    fig, axes = panel(3, 3)
    for ax, field, name in zip(axes, ('images', 'instances', 'instances_per_image'),
                              ('Imagens', 'Instâncias', 'Instâncias por imagem')):
        bars = ax.barh(names[::-1], summary[field][::-1], color=colors[::-1])
        ax.bar_label(bars, fmt=lambda value: pt_number(value, 2 if field == 'instances_per_image' else 0),
                     fontsize=9, padding=3)
        ax.set_title(name)
        ax.margins(x=.16)
    fig.supxlabel(budget_note(summary), fontsize=10)
    out.figure(fig, '03.1', 'quantidades', 'Imagens e instâncias por conjunto', tables=['dataset_summary'], priority=True)
    fig, axes = panel(2, 2)
    for ax, group_key, title in zip(axes, ('domain', 'source_group'), ('Domínio', 'Fonte registrada')):
        dimensions = ['dataset', group_key]
        data = sources.groupby(dimensions).images.sum().unstack(fill_value=0).reindex(summary.dataset).fillna(0)
        left = np.zeros(len(data))
        for i, (group, values) in enumerate(data.items()):
            color = DOMAINS[group][1] if group_key == 'domain' else plt.colormaps['tab20'](i % 20)
            text = DOMAINS[group][0] if group_key == 'domain' else fill(group.replace('_', ' '), 22)
            ax.barh(names, values, left=left, label=text, color=color)
            left += values.to_numpy()
        ax.invert_yaxis()
        ax.set_title(title)
        if group_key == 'domain':
            ax.legend(fontsize=10, ncols=2, loc='upper center', bbox_to_anchor=(.5, -.07), frameon=False)
        else:
            handles, legend_labels = ax.get_legend_handles_labels()
            if handles:
                # A legenda das fontes usa a largura da prancha, sem comprimir o painel.
                fig.legend(handles, legend_labels, fontsize=9, ncols=min(6, len(handles)),
                           loc='outside lower center', frameon=False, title='Fontes de imagem')
    out.figure(fig, '03.1', 'composicao_fontes', 'Composição por origem', tables=['source_groups_summary'], priority=True)
    if out.args.pilot:
        return
    fig, axes = panel(len(summary), 4)
    for ax, dataset in zip(axes, summary.dataset):
        subset = sources[sources.dataset == dataset].groupby('group').images.sum().sort_values()
        ax.barh(subset.index, subset, color=DATASETS[dataset][1])
        ax.tick_params(labelsize=7)
        ax.set_title(DATASETS[dataset][0], fontsize=10)
    out.figure(fig, '03.1', 'grupos_experimentais', 'Imagens por grupo experimental', tables=['source_groups_summary'])
    if class_data.instances.notna().any():
        fig, axes = panel(3, 3)
        for ax, key, title in zip(axes, ('instances', 'instance_pct', 'images_with_class'),
                                  ('Instâncias', '% de instâncias', 'Imagens contendo a classe')):
            for i, (cls, (label, color)) in enumerate(CLASS_NAMES.items()):
                values = class_data[class_data.ball_class == cls].set_index('dataset')[key].reindex(summary.dataset)
                ax.barh(np.arange(len(names))+(i-1)*.24, values, height=.23,
                        label=label, color=color, edgecolor='#334155', linewidth=.5)
            ax.set_yticks(range(len(names)), names)
            ax.invert_yaxis()
            ax.set_title(title)
            ax.legend(fontsize=8)
        out.figure(fig, '03.1', 'classes_color', 'Distribuição das classes Color', tables=['class_distribution'])


def group_box(ax, data, key, datasets, *, log=False, compact=False):
    values = [data.loc[data.dataset == d, key].dropna().to_numpy() for d in datasets]
    boxes = ax.boxplot(values, patch_artist=True, whis=1.5, showmeans=True, showfliers=True,
                       meanprops={'marker': 'D', 'markerfacecolor': '#0F172A', 'markeredgecolor': 'white', 'markersize': 5},
                       flierprops={'markersize': 3, 'alpha': .5})
    for patch, dataset in zip(boxes['boxes'], datasets):
        patch.set_facecolor(DATASETS[dataset][1])
        patch.set_alpha(.55)
    titles = [DATASETS[d][0].replace(' ', '\n', 1) if compact else DATASETS[d][0] for d in datasets]
    ax.set_xticks(range(1, len(values)+1), [f'{title}\nn={len(v)}' for title, v in zip(titles, values)],
                  rotation=0 if compact else 18, ha='center' if compact else 'right', fontsize=7 if compact else 8)
    if log:
        ax.set_yscale('log')
    ax.grid(axis='y', alpha=.18)


def plot_ecdf(ax, data, key, datasets, *, log=False):
    for dataset in datasets:
        x, y = ecdf(data.loc[data.dataset == dataset, key].dropna().to_numpy())
        if len(x):
            ax.step(x, y, where='post', color=DATASETS[dataset][1], label=DATASETS[dataset][0])
    if log:
        ax.set_xscale('log')
    ax.set_ylim(0, 100)
    ax.set_ylabel('Acumulado (%)')
    ax.grid(alpha=.18)


def density(out, images):
    summaries, frequencies_rows, curves = [], [], []
    for dataset in out.args.datasets:
        values = images.loc[images.dataset == dataset, 'instances'].to_numpy(dtype=int)
        summaries.append(dict(dataset=dataset, **describe(values)))
        counts, pct = frequencies(values, DENSITY_EDGES)
        frequencies_rows.extend(dict(dataset=dataset, band=k, count=c, pct=p)
                                for k, c, p in zip(DENSITY_NAMES, counts, pct))
        x, y = ecdf(values)
        curves.extend(dict(dataset=dataset, objects=a, cumulative_pct=b) for a, b in zip(x, y))
    freq = pd.DataFrame(frequencies_rows)
    for name, rows in [('density_statistics', summaries), ('density_frequency', freq), ('density_ecdf', curves)]:
        out.csv(name, rows)
    training = [d for d in out.args.datasets if d.startswith('train_')]
    evaluation = [d for d in out.args.datasets if d not in training]
    averages = images.groupby('dataset').instances.mean()
    density_note = ''
    if 'test_synthetic' in averages and len(other := averages.reindex(evaluation).drop('test_synthetic').dropna()):
        density_note = (f'Test Synthetic: {pt_number(averages["test_synthetic"])} instâncias por imagem. '
                        f'Demais conjuntos deste painel: {pt_number(other.min())} a {pt_number(other.max())}.')
    scopes = [('avaliacao', evaluation or training)] if out.args.pilot else [('treino', training), ('avaliacao', evaluation)]
    for kind, datasets in scopes:
        if not datasets:
            continue
        fig, axes = panel(2, 2)
        for ax, metric, title in zip(axes, ('count', 'pct'), ('Imagens por faixa', 'Percentual de imagens por faixa')):
            span = .82 / len(datasets)
            for i, dataset in enumerate(datasets):
                ax.bar(np.arange(len(DENSITY_NAMES))+(i-(len(datasets)-1)/2)*span,
                       freq.loc[freq.dataset == dataset, metric], width=span,
                       label=DATASETS[dataset][0], color=DATASETS[dataset][1])
            ax.set_xticks(range(len(DENSITY_NAMES)), DENSITY_NAMES)
            ax.set_xlabel('Instâncias por imagem · faixas discretas')
            ax.set_title(title)
            ax.legend(fontsize=8)
        notes = [density_note if 'test_synthetic' in datasets else '', BLUE_NOTE if 'test_blue' in datasets else '']
        if any(notes):
            fig.supxlabel('\n'.join(note for note in notes if note), fontsize=10)
        out.figure(fig, '03.2', f'frequencias_{kind}', 'Densidade de objetos por imagem',
                   datasets=datasets, tables=['density_frequency'], priority=True)
        if not out.args.pilot:
            fig, axes = panel(2, 2)
            group_box(axes[0], images, 'instances', datasets)
            plot_ecdf(axes[1], images, 'instances', datasets)
            axes[0].set_ylabel('Instâncias por imagem')
            axes[1].set_xlabel('Instâncias por imagem')
            axes[1].legend(fontsize=8)
            if any(notes):
                fig.supxlabel('\n'.join(note for note in notes if note), fontsize=10)
            out.figure(fig, '03.2', f'boxplot_ecdf_{kind}', 'Distribuição empírica da densidade',
                       datasets=datasets, tables=['image_statistics', 'density_statistics', 'density_ecdf'])


def spatial_lognorm(matrices):
    positive = [matrix[np.isfinite(matrix) & (matrix > 0)] for matrix in matrices.values()]
    values = np.concatenate(positive)
    low, high = (float(values.min()), float(values.max())) if len(values) else (1, 10)
    return LogNorm(vmin=low, vmax=high if high > low else low*10)


def heat_panels(out, rep, matrices, name, title, unit, tables, *, priority=False, cmap='viridis',
                note='', unit_aspect=True, log=False, integer=False):
    fig, axes = panel(len(matrices))
    finite = np.concatenate([m[np.isfinite(m)] for m in matrices.values()])
    limit = max(float(finite.max()), .001) if len(finite) else 1
    color = plt.colormaps[cmap].with_extremes(bad='#E2E8F0')
    scale = {'norm': spatial_lognorm(matrices)} if log else {'vmin': 0, 'vmax': limit}
    for (dataset, matrix), ax in zip(matrices.items(), axes):
        edges = np.linspace(0, 1, len(matrix)+1)
        plot_values = np.ma.masked_invalid(matrix)
        if log:
            plot_values = np.ma.masked_less_equal(plot_values, 0)
        mesh = ax.pcolormesh(edges, edges, plot_values, cmap=color, shading='flat', **scale)
        ax.set(xlim=(0, 1), ylim=(1, 0), title=DATASETS[dataset][0])
        if len(matrix) == 3:
            for i, j in np.ndindex(3, 3):
                value = matrix[i, j]
                shown = np.isfinite(value) and (not log or value > 0)
                shade = color(mesh.norm(value))[:3] if shown else (1, 1, 1)
                ax.text((j+.5)/3, (i+.5)/3, pt_number(value, 0 if integer else 2) if shown else '—',
                        ha='center', va='center', fontsize=9,
                        color='white' if np.dot(shade, [.2126, .7152, .0722]) < .45 else '#0F172A')
        if unit_aspect:
            ax.set_aspect('equal')
    fmt = FuncFormatter(lambda value, _: f'{value:.3g}'.replace('.', ',')) if log else None
    bar = fig.colorbar(mesh, ax=axes, shrink=.78, label=unit, format=fmt)
    bar.solids.set_rasterized(False)
    labels = ['Coordenadas normalizadas da imagem · X à direita e Y para baixo · sem conversão para a quadra física.']
    if log:
        labels.append('Escala logarítmica compartilhada entre conjuntos · cinza indica célula vazia ou sem dados.')
    if note:
        labels.append(note)
    fig.supxlabel('\n'.join(labels), fontsize=9)
    out.figure(fig, rep, name, title, datasets=list(matrices), tables=tables, priority=priority)


def spatial(out, images, boxes):
    n = out.args.grid_size
    matrices = {key: {} for key in ('absolute', 'relative', 'weighted')}
    rows, indicators, margins, grid3, subsamples, positive_rows = [], [], [], [], [], []
    positive_maps, positive_grids = {}, {}
    subsets = {d: boxes[boxes.dataset == d] for d in out.args.datasets}
    sample_n = min((len(data) for data in subsets.values() if len(data)), default=0)
    seed_list = [out.args.seed + k for k in range(10)]
    for dataset, data in subsets.items():
        values = spatial_grid(data, n)
        positive = data.image.nunique()
        for size, grids, weights in [(n, positive_maps, values[2]), (3, positive_grids, spatial_grid(data, 3)[2])]:
            percent = positive_image_percent(weights, positive)
            grids[dataset] = percent
            positive_rows.extend(dict(dataset=dataset, grid='centers' if grids is positive_maps else 'regions',
                                      grid_size=size, row=i, col=j, positive_images=positive, pct=percent[i,j])
                                 for i,j in np.ndindex(size,size))
        entropy, occupied = spatial_indicators(values[0])
        indicators.append(dict(dataset=dataset, grid_size=n, n=len(data), entropy=entropy, occupied_pct=occupied,
                               center_x=data.x.mean(), center_y=data.y.mean(), sd_x=data.x.std(), sd_y=data.y.std(),
                               negatives=int(images.loc[images.dataset == dataset, 'instances'].eq(0).sum())))
        rows.extend(dict(dataset=dataset, row=i, col=j, count=c, pct=p, weighted=w)
                    for (i, j), (c, p, w) in zip(np.ndindex(n, n), zip(*(a.ravel() for a in values))))
        grid3.extend(dict(dataset=dataset, row=i, col=j, count=c, pct=p, weighted=w)
                     for (i, j), (c, p, w) in zip(np.ndindex(3, 3), zip(*(a.ravel() for a in spatial_grid(data, 3)))))
        for key, value in zip(matrices, values):
            matrices[key][dataset] = value
        for axis in ('x', 'y'):
            edges = np.linspace(0, 1, n+1)
            counts, pct = frequencies(data[axis].to_numpy(dtype=float), edges)
            margins.extend(dict(dataset=dataset, axis=axis, low=a, high=b, count=c, pct=p)
                           for a, b, c, p in zip(edges[:-1], edges[1:], counts, pct))
        if sample_n and len(data):
            for seed in seed_list:
                sampled = data.iloc[np.random.default_rng(seed).choice(len(data), sample_n, replace=False)]
                ent, occ = spatial_indicators(spatial_grid(sampled, n)[0])
                subsamples.append(dict(dataset=dataset, n=sample_n, seed=seed, entropy=ent, occupied_pct=occ))
    for name, content in [('spatial_statistics', indicators), ('spatial_cells', rows), ('spatial_grid_3x3', grid3),
                          ('spatial_marginals', margins), ('spatial_equal_subsamples', subsamples),
                          ('spatial_weighted_positive_pct', positive_rows),
                          ('spatial_equal_subsamples_summary', summarize_subsamples(subsamples))]:
        out.csv(name, content)
    if not out.args.pilot:
        shutil.copyfile(out.root/'tables/spatial_equal_subsamples_summary.csv',
                        out.root/'presentation/spatial_equal_subsamples_summary.csv')
    captions = {'absolute': ('Frequência absoluta', 'Instâncias'),
                'relative': ('Frequência relativa', '% das instâncias'),
                'weighted': ('Frequência ponderada por imagem', 'Soma de pesos 1/n')}
    for key in ('relative',) if out.args.pilot else matrices:
        title, unit = captions[key]
        heat_panels(out, '03.3', matrices[key], f'centros_{key}', title + ' dos centros das caixas', unit,
                    ['spatial_cells'], priority=key == 'relative')
    if not out.args.pilot or out.args.revision_pilot:
        keys = ('relative',) if out.args.pilot else matrices
        for key in keys:
            title, unit = captions[key]
            heat_panels(out, '03.3', matrices[key], f'centros_{key}_log', f'{title} dos centros · escala log',
                        unit, ['spatial_cells'], priority=key == 'relative', log=True)
        for suffix in ('', '_log'):
            heat_panels(out, '03.3', positive_maps, f'centros_ponderados_positivas{suffix}',
                        'Centros ponderados por imagem positiva' + (' · escala log' if suffix else ''),
                        '% do peso total das imagens positivas', ['spatial_weighted_positive_pct'],
                        log=bool(suffix), priority=not suffix)
        heat_panels(out, '03.3', positive_grids, 'grade_3x3_ponderada_positivas',
                    'Grade 3 × 3 · Centros ponderados por imagem positiva', '% do peso total das imagens positivas',
                    ['spatial_weighted_positive_pct'])
    if out.args.pilot:
        if out.args.revision_pilot:
            regions = {d: spatial_grid(data, 3)[0] for d, data in subsets.items()}
            heat_panels(out, '03.3', regions, 'grade_3x3_absolute', 'Grade 3 × 3 · Frequência absoluta',
                        'Instâncias', ['spatial_grid_3x3'], integer=True)
        return
    fig, axes = panel(2, 2)
    marginal_frame = pd.DataFrame(margins)
    shared_limit = marginal_frame.pct.max()
    for ax, axis in zip(axes, ('x', 'y')):
        for dataset in subsets:
            data = marginal_frame[(marginal_frame.dataset == dataset) & (marginal_frame.axis == axis)]
            ax.stairs(data.pct, np.r_[data.low, data.high.iloc[-1]], color=DATASETS[dataset][1],
                      label=DATASETS[dataset][0], baseline=None)
        ax.set(xlim=(0, 1), ylim=(0, shared_limit*1.05 if np.isfinite(shared_limit) and shared_limit else 1),
               xlabel=f'{axis.upper()} normalizado', ylabel='Instâncias (%)')
        ax.legend(fontsize=7)
    out.figure(fig, '03.3', 'marginais', 'Distribuições marginais dos centros', tables=['spatial_marginals'])
    for i, key in enumerate(('absolute', 'relative', 'weighted')):
        regions = {d: spatial_grid(data, 3)[i] for d, data in subsets.items()}
        title, unit = captions[key]
        heat_panels(out, '03.3', regions, f'grade_3x3_{key}', f'Grade 3 × 3 · {title}', unit, ['spatial_grid_3x3'],
                    integer=key == 'absolute')
    for cls, (label, _) in CLASS_NAMES.items():
        selection = {d: spatial_grid(data[data.ball_class == cls], n)[1] for d, data in subsets.items()}
        if any(np.isfinite(matrix).any() for matrix in selection.values()):
            tab = [dict(dataset=d, row=i, col=j, pct=matrix[i, j], ball_class=cls)
                   for d, matrix in selection.items() for i, j in np.ndindex(n, n)]
            out.csv(f'spatial_class_{cls}', tab)
            heat_panels(out, '03.3', selection, f'centros_{cls}', f'Centros da classe {label}',
                        '% das instâncias da classe', [f'spatial_class_{cls}'])


def positive_image_percent(weights, positive):
    return weights*(100/positive) if positive else np.full(weights.shape, np.nan)


def summarize_subsamples(rows):
    fields = ['dataset', 'n', 'repetitions', 'entropy_mean', 'entropy_sd', 'occupied_pct_mean', 'occupied_pct_sd']
    if not rows:
        return pd.DataFrame(columns=fields)
    return pd.DataFrame(rows).groupby(['dataset', 'n'], sort=False).agg(
        repetitions=('seed', 'count'), entropy_mean=('entropy','mean'), entropy_sd=('entropy','std'),
        occupied_pct_mean=('occupied_pct','mean'), occupied_pct_sd=('occupied_pct','std'),
    ).reset_index()


def bbox_analysis(out, dimensions):
    full = ('equivalent_px', 'shortest_px', 'width_px', 'height_px', 'area_px2', 'aspect_ratio', 'area_relative')
    summary, bins, thresholds = [], [], []
    for (dataset, r), records in dimensions.groupby(['dataset', 'resolution'], sort=False):
        for key in full:
            data = records[key].to_numpy()
            summary.append(dict(dataset=dataset, resolution=r, measure=key, **describe(data)))
            if key in full[:2]:
                counts, pct = frequencies(data, SIZE_EDGES)
                bins.extend(dict(dataset=dataset, resolution=r, measure=key, band=k, count=c, pct=p)
                            for k, c, p in zip(SIZE_NAMES, counts, pct))
                thresholds.extend(dict(dataset=dataset, resolution=r, measure=key, below=t,
                                       count=int((data < t).sum()), pct=100*np.mean(data < t)) for t in SIZE_EDGES[1:-1])
    for name, content in [('bbox_statistics', summary), ('bbox_size_bands', bins), ('bbox_thresholds', thresholds)]:
        out.csv(name, content)
    rs = list(map(str, out.args.resolutions))
    if {'640', '960'} <= set(rs) and (not out.args.pilot or out.args.revision_pilot):
        bbox_threshold_bars(out, thresholds)
    best = '960' if '960' in rs else rs[0]
    selection = dimensions[dimensions.resolution == best]
    fig, axes = panel(2, 2)
    group_box(axes[0], selection, 'equivalent_px', out.args.datasets, log=True)
    plot_ecdf(axes[1], selection, 'equivalent_px', out.args.datasets, log=True)
    axes[0].set_ylabel('Dimensão equivalente (px, escala log)')
    axes[1].set_xlabel('Dimensão equivalente (px, escala log)')
    axes[1].legend(fontsize=8)
    out.figure(fig, '03.4', f'tamanhos_{best}', f'Dimensões das caixas · {resolution_label(best)}',
               tables=['bbox_instances', 'bbox_statistics'], priority=True)
    if out.args.pilot:
        return
    fig, axes = panel(len(rs), 3)
    positive = dimensions.equivalent_px[dimensions.equivalent_px > 0]
    limits = (positive.min()*.9, positive.max()*1.1) if len(positive) else (1, 10)
    for ax, r in zip(axes, rs):
        plot_ecdf(ax, dimensions[dimensions.resolution == r], 'equivalent_px', out.args.datasets, log=True)
        ax.set(xlim=limits, title=resolution_label(r))
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=7)
    fig.supxlabel('Dimensão equivalente (px, escala log)')
    out.figure(fig, '03.4', 'ecdf_resolucoes', 'Escala das caixas por resolução', tables=['bbox_instances'])
    threshold_data = pd.DataFrame(thresholds, columns=['dataset', 'resolution', 'measure', 'below', 'count', 'pct'])
    if {'640', '960'} <= set(rs):
        fig, axes = panel(2, 2)
        for ax, metric, title in zip(axes, full[:2], ('Dimensão equivalente', 'Menor dimensão')):
            for dataset in out.args.datasets:
                for r, line in [('640', '--'), ('960', '-')]:
                    rows = threshold_data[(threshold_data.dataset == dataset) & (threshold_data.measure == metric)
                                          & (threshold_data.resolution == r)]
                    ax.plot(rows.below, rows.pct, linestyle=line, color=DATASETS[dataset][1],
                            marker='.', label=f'{DATASETS[dataset][0]} · {r}')
            ax.set(ylim=(0, 100), ylabel='Instâncias abaixo do limiar (%)', xlabel='Limiar (px)', title=title)
        axes[-1].legend(ncols=2, fontsize=6, loc='best')
        out.figure(fig, '03.4', 'limiares_640_960', 'Objetos abaixo dos limiares · simulações 640 e 960',
                   tables=['bbox_thresholds'], priority=True)
    fig, axes = panel(len(out.args.datasets))
    sizes = selection[['width_px', 'height_px']].to_numpy(dtype=float)
    lim = (max(float(sizes.min())*.85, .001), float(sizes.max())*1.15) if len(sizes) else (1, 10)
    for ax, d in zip(axes, out.args.datasets):
        data = selection[selection.dataset == d]
        ax.scatter(data.width_px, data.height_px, s=5, alpha=.25, c=DATASETS[d][1], linewidths=0)
        ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, title=DATASETS[d][0])
    fig.supxlabel('Largura (px, log)')
    fig.supylabel('Altura (px, log)')
    out.figure(fig, '03.4', 'largura_altura', 'Largura × altura · ' + resolution_label(best), tables=['bbox_instances'])
    fig, axes = panel(2, 2)
    group_box(axes[0], selection, 'aspect_ratio', out.args.datasets, log=True)
    plot_ecdf(axes[1], selection, 'aspect_ratio', out.args.datasets, log=True)
    axes[1].legend(fontsize=7)
    fig.supxlabel('Razão largura/altura (escala log)')
    out.figure(fig, '03.4', 'razao_aspecto', 'Proporção das caixas originais', tables=['bbox_instances'])
    region_rows, by_dataset = [], {}
    for dataset in out.args.datasets:
        data = selection[selection.dataset == dataset].copy()
        data['row'], data['col'] = (np.minimum((data[c].astype(float)*3).astype(int), 2) for c in ('y', 'x'))
        median = data.groupby(['row', 'col']).equivalent_px.median()
        mat = np.full((3, 3), np.nan)
        for (i, j), value in median.items():
            mat[i, j] = value
        region_rows.extend(dict(dataset=dataset, row=i, col=j, median_px=mat[i, j], resolution=best)
                           for i, j in np.ndindex(3, 3))
        by_dataset[dataset] = mat
    out.csv('bbox_median_regions', region_rows)
    heat_panels(out, '03.4', by_dataset, 'dimensao_mediana', f'Dimensão equivalente mediana · {resolution_label(best)}',
                'Mediana (px)', ['bbox_median_regions'], cmap='magma')
    if selection.ball_class.isin(CLASS_NAMES).any():
        fig, axes = panel(len(out.args.datasets))
        for ax, d in zip(axes, out.args.datasets):
            c = selection[selection.dataset == d]
            for cls, (label, color) in CLASS_NAMES.items():
                x, y = ecdf(c.loc[c.ball_class == cls, 'equivalent_px'].to_numpy(dtype=float))
                ax.step(x, y, where='post', label=label, color='#334155' if cls == 'jack' else color,
                        linestyle='--' if cls == 'jack' else '-')
            ax.set(xscale='log', xlim=limits, ylim=(0, 100), title=DATASETS[d][0])
        axes[0].legend(fontsize=8)
        fig.supxlabel('Dimensão equivalente (px, log)')
        fig.supylabel('Acumulado (%)')
        out.figure(fig, '03.4', 'tamanho_classes', 'Tamanho das caixas por classe · ' + resolution_label(best),
                   tables=['bbox_instances'])


def resolution_label(size):
    return 'resolução original' if size == 'original' else f'{size} px simulados'


def bbox_threshold_bars(out, thresholds):
    data = pd.DataFrame(thresholds, columns=['dataset','resolution','measure','below','count','pct'])
    data = data[data.measure.eq('equivalent_px') & data.resolution.isin(('640','960')) & data.below.isin((8,16))]
    out.csv('bbox_thresholds_8_16', data)
    fig, axes = panel(2, 2)
    positions = np.arange(len(out.args.datasets))
    colors = [DATASETS[d][1] for d in out.args.datasets]
    for ax, threshold in zip(axes, (8,16)):
        values = data[data.below.eq(threshold)].set_index(['dataset','resolution'])
        if 'test_p1p2' in out.args.datasets:
            i = out.args.datasets.index('test_p1p2')
            ax.axhspan(i-.46, i+.46, color='#E0F2FE', zorder=0)
        for offset, resolution, hatch in [(-.17,'640','//'),(.17,'960',None)]:
            estimates = [values.pct.get((d,resolution), np.nan) for d in out.args.datasets]
            bars = ax.barh(positions+offset, estimates, height=.29, color='white' if hatch else colors,
                           edgecolor=colors, hatch=hatch, label=f'{resolution} px', zorder=2)
            if 'test_p1p2' in out.args.datasets and np.isfinite(value:=estimates[i]):
                x = max(value-1.5, 1.5) if value>=85 else value+1.5
                ax.text(x, bars[i].get_y()+bars[i].get_height()/2, f'{pt_number(value)}%',
                        ha='right' if value>=85 else 'left', va='center', fontweight='bold', fontsize=9)
        ax.set_yticks(positions,[DATASETS[d][0] for d in out.args.datasets])
        if 'test_p1p2' in out.args.datasets:
            ax.get_yticklabels()[i].set_fontweight('bold')
        ax.set(xlim=(0,100), title=f'Menos de {threshold} px', xlabel='Proporção de instâncias (%)')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
    axes[1].legend(loc='lower right', fontsize=10)
    fig.supxlabel('Dimensão equivalente = raiz quadrada da área da caixa.\n'
                  'Simulação geométrica em 640 e 960 px. O desempenho dos detectores está fora do escopo.',
                  fontsize=10)
    out.figure(fig,'03.4','comparacao_8_16_640_960','Objetos pequenos · proporção por resolução simulada',
               tables=['bbox_thresholds_8_16'], priority=True)


def visual_figures(out, visual, samples):
    rows = [dict(dataset=d, property=key, **describe(visual.loc[visual.dataset == d, key].dropna()))
            for d in out.args.datasets for key in VISUAL]
    out.csv('visual_statistics', rows)
    summary = ('l_mean', 'l_sd', 's_mean', 'edge_pct', 'lap_var', 'colorfulness')
    fig, axes = panel(len(summary), 3)
    for ax, key in zip(axes, summary):
        group_box(ax, visual, key, out.args.datasets, compact=True)
        ax.set_title(VISUAL[key])
    out.figure(fig, '03.5', 'propriedades_visuais', 'Propriedades visuais por conjunto',
               tables=['image_statistics', 'visual_statistics'], priority=True)
    if out.args.pilot:
        return
    histogram_rows = []
    for keys, suffix in [(tuple(VISUAL)[:6], 'luminosidade'), (tuple(VISUAL)[6:], 'textura_cor')]:
        for kind in ('histogramas', 'boxplots', 'ecdf'):
            fig, axes = panel(len(keys), 3)
            for ax, key in zip(axes, keys):
                if kind == 'boxplots':
                    group_box(ax, visual, key, out.args.datasets, compact=True)
                elif kind == 'ecdf':
                    plot_ecdf(ax, visual, key, out.args.datasets)
                else:
                    edges = np.histogram_bin_edges(visual[key].dropna(), bins=20)
                    for dataset in out.args.datasets:
                        x = visual.loc[visual.dataset == dataset, key].dropna()
                        counts, pct = frequencies(x, edges)
                        ax.stairs(pct, edges, label=DATASETS[dataset][0], color=DATASETS[dataset][1])
                        histogram_rows.extend(dict(property=key, dataset=dataset, left=l, right=r, count=n, pct=p)
                                              for l, r, n, p in zip(edges, edges[1:], counts, pct))
                    ax.set_ylabel('Imagens por faixa (%)')
                ax.set_title(VISUAL[key])
            if axes[-1].get_legend_handles_labels()[0]:
                axes[-1].legend(fontsize=7)
            out.figure(fig, '03.5', f'{kind}_{suffix}', f'{kind.capitalize()} · {suffix.replace("_", " e ")}',
                       tables=['image_statistics', 'visual_histograms'] if kind == 'histogramas' else ['image_statistics'])
    out.csv('visual_histograms', histogram_rows)
    centers, assignments = palette(visual, samples, out.args.seed)
    out.csv('palette_centers', centers)
    out.csv('palette_pixels', assignments)
    if len(centers):
        fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
        left = np.zeros(len(out.args.datasets))
        observed = assignments.groupby(['dataset', 'cluster']).pct.mean().unstack(fill_value=0).reindex(out.args.datasets)
        for i, row in centers.iterrows():
            values = observed[i]
            ax.barh([DATASETS[d][0] for d in out.args.datasets], values, left=left, color=[row.R, row.G, row.B],
                    edgecolor='#475569', linewidth=.4, label=str(i))
            left += values.fillna(0).to_numpy()
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel='Percentual de pixels amostrados por imagem')
        ax.legend(title='Cluster CIELAB', ncols=len(centers), fontsize=8)
        out.figure(fig, '03.5', 'paleta_compartilhada', 'Paleta compartilhada · ajuste balanceado Real/Synthetic',
                   tables=['palette_centers', 'palette_pixels'])


def spread(data, fields, limit):
    if data.empty:
        return []
    x = data[fields].to_numpy(dtype=float)
    sd = x.std(axis=0)
    z = (x-x.mean(axis=0)) / np.where(sd > 0, sd, 1)
    ordered = [int((z*z).sum(axis=1).argmin())]
    nearest = np.full(len(z), np.inf)
    while len(ordered) < min(limit, len(z)):
        nearest = np.minimum(nearest, ((z-z[ordered[-1]])**2).sum(axis=1))
        nearest[ordered] = -1
        ordered.append(int(nearest.argmax()))
    return data.iloc[ordered].image.tolist()


def mosaic_selection(visual, boxes, seed):
    unique = visual.drop_duplicates('image').sort_values('image')
    rng = np.random.default_rng(seed)
    random_images = [name for _, cohort in unique.groupby('domain', sort=True)
                     for name in rng.choice(cohort.image.to_numpy(), min(len(cohort), 6), replace=False)]
    groups = unique.groupby(['domain', 'source_group'], sort=True).head(1).image.tolist()
    synthetic = unique[unique.domain == 'synthetic']
    synthetics = synthetic.groupby('source_group', sort=True).head(2).image.tolist()
    properties = ['l_mean', 'l_sd', 's_mean', 'edge_pct', 'lap_var', 'colorfulness']
    extremes = [name for prop in ('l_mean', 's_mean', 'edge_pct', 'colorfulness')
                for name in [unique.nsmallest(1, prop).image.iloc[0], unique.nlargest(1, prop).image.iloc[0]]] if len(unique) else []
    well_ordered = unique.sort_values(['instances', 'image']).image.tolist()
    distribution = lambda seq: [seq[i] for i in np.linspace(0, len(seq)-1, min(12, len(seq))).astype(int)]
    sizes = boxes.drop_duplicates(['image', 'annotation_id']).groupby('image').equivalent_px.median().sort_values(kind='stable')
    return {
        'amostra_aleatoria': ('Aleatória por domínio · seed fixa', random_images),
        'fontes_grupos': ('Seleção intencional · primeira imagem por fonte', groups),
        'diversidade_visual': ('Seleção intencional · cobertura maximin em descritores padronizados', spread(unique, properties, 12)),
        'extremos_visuais': ('Seleção intencional · extremos de luminosidade, saturação, bordas e colorfulness', extremes),
        'densidades': ('Seleção intencional · quantis da densidade', distribution(well_ordered)),
        'tamanhos': ('Seleção intencional · quantis da mediana de tamanho por imagem', distribution(sizes.index.tolist())),
        'ambientes_sinteticos': ('Seleção intencional · até duas imagens por fonte sintética', synthetics),
    }


def mosaics(out, inventory, visual, dimensions):
    first = dimensions[dimensions.resolution == dimensions.resolution.iloc[0]] if len(dimensions) else dimensions
    for_mosaic = first.copy()
    for_mosaic['equivalent_px'] = np.sqrt(for_mosaic.w*for_mosaic.width*for_mosaic.h*for_mosaic.height)
    selection = mosaic_selection(visual, for_mosaic, out.args.seed)
    if out.args.revision_pilot:
        selection = {key: selection[key] for key in ('amostra_aleatoria', 'extremos_visuais', 'ambientes_sinteticos')}
    qualitative = {}
    if out.args.qualitative_notes:
        table = pd.read_csv(out.args.qualitative_notes, dtype=str, keep_default_na=False)
        require('image' in table and not table.image.duplicated().any(), 'Notas qualitativas precisam de um ID image único')
        require(set(table.image) <= set(inventory.photos), 'Notas qualitativas contêm imagens desconhecidas no recorte')
        inventory.hash(out.args.qualitative_notes)
        out.csv('qualitative_notes', table)
        qualitative = table.set_index('image').to_dict('index')
        selection['observacoes_qualitativas'] = ('Seleção intencional · notas fornecidas', list(qualitative))
    dedup = for_mosaic.drop_duplicates(['image', 'annotation_id'])
    annotations = {name: group for name, group in dedup.groupby('image')}
    rows = []
    for key, (method, names) in selection.items():
        names = list(dict.fromkeys(names))
        for i, name in enumerate(names):
            photo = inventory.photos[name]
            rows.append(dict(board=key, position=i+1, image=name, file_name=photo.row['file_name'],
                             group=photo.row['group'], source_group=photo.row['source_group'], method=method,
                             seed=out.args.seed if key == 'amostra_aleatoria' else None))
        for start in range(0, len(names), 12):
            page = names[start:start+12]
            for overlay in (False, True):
                fig, axes = mosaic_panel(len(page))
                for ax, name in zip(axes, page):
                    photo = inventory.photos[name]
                    with Image.open(photo.path) as image:
                        image.thumbnail((900, 650), Image.Resampling.LANCZOS)
                        ax.imshow(np.asarray(image.convert('RGB')), extent=(0, 1, 1, 0), aspect=photo.height/photo.width)
                    if overlay and name in annotations:
                        for box in annotations[name].itertuples():
                            color = CLASS_NAMES[box.ball_class][1] if box.ball_class in CLASS_NAMES else '#F7DE25'
                            for stroke, width in [('#0F172A', 1.25), (color, .75)]:
                                ax.add_patch(Rectangle((box.x-box.w/2, box.y-box.h/2), box.w, box.h,
                                                       fill=False, ec=stroke, lw=width))
                    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(1, 0))
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    file_name = abbreviated_filename(photo.row['file_name'])
                    groups = ' · '.join(dict.fromkeys([photo.row['source_group'], photo.row['group']]))
                    caption = f'{file_name}\n{fill(groups, 34)}'
                    if key == 'observacoes_qualitativas':
                        annotation = ' · '.join(f'{k}: {v}' for k, v in qualitative[name].items() if v)
                        caption += '\n' + (annotation[:86]+'…' if len(annotation) > 86 else annotation)
                    ax.set_title(caption, fontsize=9)
                fig.supxlabel(method, fontsize=10)
                version = 'caixas' if overlay else 'original'
                out.figure(fig, '03.5', f'{key}_{start//12+1:02}_{version}', key.replace('_', ' ').capitalize(),
                           tables=['mosaic_selection', 'bbox_instances'] if overlay else ['mosaic_selection'],
                           raster=True, priority=key in ('amostra_aleatoria', 'ambientes_sinteticos')
                           and start == 0 and not overlay)
    rows.extend(small_object_crops(out, inventory, dimensions))
    out.csv('mosaic_selection', pd.DataFrame(rows, columns=['board', 'position', 'image', 'file_name', 'group',
                                                           'source_group', 'method', 'seed']))


def abbreviated_filename(name, maximum=28):
    # A legenda usa a fonte disponível nas exportações. O CSV preserva o nome original.
    name = ''.join(chr(ord(char)-0x1F1E6+ord('A')) if 0x1F1E6 <= ord(char) <= 0x1F1FF
                   else char for char in unicodedata.normalize('NFKC',name) if ord(char)<=0xFFFF
                   or 0x1F1E6 <= ord(char) <= 0x1F1FF)
    if len(name) <= maximum:
        return name
    keep = maximum//2
    return f'{name[:keep]}…{name[-(maximum-keep-1):]}'


def mosaic_panel(n):
    row_count = math.ceil(n/4)
    cells = [(n//row_count)+(i < n%row_count) for i in range(row_count)]
    fig = plt.figure(figsize=(12.8,7.2), layout='constrained')
    spec = fig.add_gridspec(row_count,12)
    axes = [fig.add_subplot(spec[row, i*(12//count):(i+1)*(12//count)])
            for row,count in enumerate(cells) for i in range(count)]
    return fig,axes


def crop_bounds(x, y, w, h, width, height):
    center_x, center_y = x*width,y*height
    half_w, half_h = max(32, 2.5*w*width), max(32, 2.5*h*height)
    return (max(0, math.floor(center_x-half_w)), max(0, math.floor(center_y-half_h)),
            min(width, math.ceil(center_x+half_w)), min(height, math.ceil(center_y+half_h)))


def small_object_crops(out, inventory, dimensions):
    pool = dimensions[dimensions.resolution.eq('960') & dimensions.equivalent_px.lt(8)].sort_values(
        ['equivalent_px','image','annotation_id'],kind='stable')
    details, selection = [], []
    used = set()
    method = 'Seleção intencional: menor caixa abaixo de 8 px simulados em 960 por conjunto, sem repetir imagem.'
    for dataset in out.args.datasets:
        candidates = pool[pool.dataset.eq(dataset) & ~pool.image.isin(used)]
        if candidates.empty:
            continue
        row = candidates.iloc[0]
        used.add(row.image)
        photo = inventory.photos[row.image]
        x0,y0,x1,y1 = crop_bounds(row.x,row.y,row.w,row.h,photo.width,photo.height)
        identity = dict(image=row.image,file_name=photo.row['file_name'],group=photo.row['group'],
                        source_group=photo.row['source_group'])
        details.append(dict(**identity,dataset=dataset,annotation_id=row.annotation_id,equivalent_px_960=row.equivalent_px,
                            x0=x0,y0=y0,x1=x1,y1=y1))
        selection.append(dict(**identity,board='objetos_pequenos_recortes',position=len(details),method=method,seed=None))
    out.csv('small_object_crops', pd.DataFrame(details, columns=['image','file_name','group','source_group','dataset',
                                                               'annotation_id','equivalent_px_960','x0','y0','x1','y1']))
    if not details:
        return selection
    fig,axes = mosaic_panel(len(details))
    for ax,d in zip(axes,details):
        photo = inventory.photos[d['image']]
        with Image.open(photo.path) as image:
            crop = image.crop((d['x0'],d['y0'],d['x1'],d['y1'])).convert('RGB')
            ax.imshow(np.asarray(crop), interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(f'{DATASETS[d["dataset"]][0]} · {pt_number(d["equivalent_px_960"])} px em 960\n'
                     f'{abbreviated_filename(d["file_name"])} · anotação {d["annotation_id"]}', fontsize=9)
    fig.supxlabel(method+'\nRecortes do quadro original, ampliados para apresentação.', fontsize=10)
    out.figure(fig,'03.5','objetos_pequenos_recortes','Objetos pequenos · recortes ampliados',
               datasets=[d['dataset'] for d in details],tables=['small_object_crops','mosaic_selection','bbox_instances'],
               priority=True,raster=True)
    return selection


def embedding_requirements(args):
    if not args.embeddings:
        require(not args.mmd, '--mmd requer --embeddings')
        return []
    missing = []
    for module in ('torch', 'torchvision', *(() if args.skip_umap else ('umap',))):
        if importlib.util.find_spec(module) is None:
            missing.append(f'Módulo opcional ausente: {module}')
    if args.embedding_weights is None or not args.embedding_weights.is_file():
        missing.append('--embedding-weights requer um arquivo local de pesos ResNet-18')
    if not {'train_real', 'train_synthetic'} <= set(args.datasets):
        missing.append('Embeddings requerem train_real e train_synthetic para ajustar as projeções')
    return missing


def pca_coordinates(vectors, fit):
    train = vectors[fit]
    require(train.shape[0] >= 2, 'PCA requer pelo menos duas imagens únicas de treino')
    mean = train.mean(axis=0)
    _, singular, axes = np.linalg.svd(train-mean, full_matrices=False)
    require(np.sum(singular**2) > 0, 'Embeddings de treino sem variabilidade')
    components = axes[:2]
    # Fixa o sinal pelo maior carregamento absoluto de cada componente.
    components *= np.sign(components[np.arange(2), np.abs(components).argmax(axis=1)])[:, None]
    return (vectors-mean) @ components.T, singular[:2]**2 / np.sum(singular**2)


def embedding_vectors(out, inventory, names):
    import torch
    import torchvision
    from torchvision.models import resnet18, ResNet18_Weights

    args = out.args
    weight_hash = inventory.hash(args.embedding_weights)
    metadata = dict(model=args.embedding_model, weights_sha256=weight_hash, torchvision=torchvision.__version__,
                    torch=torch.__version__, feature='avgpool, 512 dimensões', device='cpu',
                    preprocessing=str(ResNet18_Weights.IMAGENET1K_V1.transforms()))
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    cache = args.embedding_cache / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(args.embedding_weights, map_location='cpu', weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False)
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    vectors = {}
    with torch.inference_mode():
        for name in names:
            photo = inventory.photos[name]
            path = cache / f'{photo.fingerprint}.npy'
            if path.is_file():
                array = np.load(path, allow_pickle=False)
            else:
                with Image.open(photo.path) as image:
                    array = model(transform(image.convert('RGB')).unsqueeze(0)).numpy()[0]
                tmp = path.with_suffix(f'.{out.root.name}.tmp')
                with tmp.open('xb') as stream:
                    np.save(stream, array, allow_pickle=False)
                tmp.replace(path)
            require(array.shape == (512,) and np.isfinite(array).all(), f'Cache de embedding inválido: {path}')
            vectors[name] = array
    metadata['cache'] = str(cache)
    return np.array(list(vectors.values())), metadata


def mmd2(x, y, gamma):
    def kernel(a, b):
        squared = np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None]-2*a@b.T, 0)
        return np.exp(-gamma*squared)

    n = len(x)
    require(n == len(y) and n > 1, 'MMD requer amostras balanceadas com n > 1')
    xx, yy = kernel(x, x), kernel(y, y)
    return ((xx.sum()-np.trace(xx))+(yy.sum()-np.trace(yy)))/(n*(n-1)) - 2*kernel(x, y).mean()


def embeddings(out, inventory, images):
    names = sorted(images.image.unique())
    vectors, metadata = embedding_vectors(out, inventory, names)
    cohorts = {d: set(images.loc[images.dataset == d, 'image']) for d in out.args.datasets}
    train = cohorts['train_real'] | cohorts['train_synthetic']
    fit = np.array([name in train for name in names])
    coordinates, explained = pca_coordinates(vectors, fit)
    projections = {'pca': coordinates}
    metadata['pca_variance_ratio'] = explained.tolist()
    if not out.args.skip_umap:
        import umap

        require(fit.sum() >= 4, 'UMAP requer pelo menos quatro imagens únicas de treino')
        settings = dict(n_neighbors=min(15, int(fit.sum())-1), n_components=2, min_dist=.1,
                        metric='euclidean', random_state=out.args.seed, transform_seed=out.args.seed,
                        n_jobs=1, init='random')
        reducer = umap.UMAP(**settings).fit(vectors[fit])
        result = np.empty((len(vectors), 2))
        result[fit] = reducer.embedding_
        if not fit.all():
            result[~fit] = reducer.transform(vectors[~fit])
        projections['umap'] = result
        metadata['umap'] = settings | {'version': umap.__version__}
    np.savez_compressed(out.root / 'tables/embeddings.npz', image=np.asarray(names), features=vectors)
    for method, projection in projections.items():
        rows = pd.DataFrame(dict(image=names, x=projection[:, 0], y=projection[:, 1], fit=fit))
        rows['hybrid'] = rows.image.isin(cohorts.get('train_hybrid', set()))
        for field in ('group', 'source_group', 'domain', 'role'):
            rows[field] = [inventory.photos[name].row[field] for name in names]
        rows['datasets'] = [';'.join(d for d, cohort in cohorts.items() if name in cohort) for name in names]
        out.csv(f'embeddings_{method}', rows)
        fig, axes = panel(2, 2)
        for ax, fitted in zip(axes, (True, False)):
            data = rows[rows.fit.eq(fitted)]
            for group in (DOMAINS if fitted else cohorts):
                subset = data[data.domain.eq(group)] if fitted else data[data.image.isin(cohorts[group])]
                label, color = DOMAINS[group] if fitted else DATASETS[group]
                if len(subset):
                    ax.scatter(subset.x, subset.y, c=color, s=13, alpha=.55, label=label)
            selected = data[data.hybrid]
            if fitted and len(selected):
                ax.scatter(selected.x, selected.y, s=37, facecolors='none', edgecolors=DATASETS['train_hybrid'][1],
                           lw=.7, label='Seleção Hybrid')
            ax.set_title('Treino único · ajuste' if fitted else 'Avaliação · projeção')
            ax.set_xlabel(f'Componente 1 ({explained[0]:.2%})' if method == 'pca' else 'Dimensão UMAP 1')
            ax.set_ylabel(f'Componente 2 ({explained[1]:.2%})' if method == 'pca' else 'Dimensão UMAP 2')
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        for axis in ('x', 'y'):
            values = rows[axis]
            margin = max((values.max()-values.min())*.04, .001)
            for ax in axes:
                getattr(ax, f'set_{axis}lim')(values.min()-margin, values.max()+margin)
        out.figure(fig, '03.5', f'embeddings_{method}', f'{method.upper()} · ResNet-18 congelada',
                   tables=[f'embeddings_{method}'], priority=method == 'pca')
        if method == 'pca':
            fig, axes = panel(2, 2)
            for ax, (domain, (label, _)) in zip(axes, DOMAINS.items()):
                for group, data in rows[rows.domain == domain].groupby('source_group', sort=True):
                    ax.scatter(data.x, data.y, s=11, alpha=.65, label=group)
                ax.set_title(label)
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
                ax.legend(fontsize=6, ncols=2)
            out.figure(fig, '03.5', 'pca_por_grupo', 'PCA · fontes registradas no manifesto', tables=['embeddings_pca'])
    if out.args.mmd:
        a, b = (np.flatnonzero([name in cohorts[f'train_{d}'] for name in names]) for d in DOMAINS)
        n = min(len(a), len(b), 200)
        gamma = 1 / vectors.shape[1]
        rows = []
        for seed in range(out.args.seed, out.args.seed+20):
            rng = np.random.default_rng(seed)
            aa, bb = (vectors[rng.choice(index, n, replace=False)].astype(np.float64) for index in (a, b))
            rows.append(dict(seed=seed, n=n, gamma=gamma, unbiased_mmd_squared=mmd2(aa, bb, gamma)))
        out.csv('embedding_mmd', rows)
        metadata['mmd'] = 'MMD² não enviesado, RBF gamma=1/d; valores podem ser negativos; resumo descritivo'
    return metadata


def cli_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--data-root', type=Path, default=DATA_ROOT)
    p.add_argument('--original-root', type=Path, default=ROOT, help='Base dos caminhos originais no manifesto.')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/dataset_analysis_v01')
    p.add_argument('--representations', nargs='+', choices=tuple(REPS), default=tuple(REPS))
    p.add_argument('--datasets', nargs='+', choices=tuple(DATASETS), default=tuple(DATASETS))
    p.add_argument('--annotation-mode', choices=('generic', 'color', 'both'), default='both')
    p.add_argument('--resolutions', nargs='+', default=('original', '640', '960', '1280', '1920'))
    p.add_argument('--grid-size', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--formats', nargs='+', choices=('png', 'pdf', 'svg'), default=('png', 'pdf', 'svg'))
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--resize-policy', choices=('long-side', 'letterbox-no-upscale'), default='long-side')
    p.add_argument('--training-config', type=Path, help='args.yaml opcional para registrar as condições efetivas.')
    p.add_argument('--qualitative-notes', type=Path, help='CSV opcional com coluna image e observações documentadas.')
    p.add_argument('--embeddings', action='store_true')
    p.add_argument('--embedding-model', choices=('resnet18',), default='resnet18')
    p.add_argument('--embedding-weights', type=Path, help='State dict local. Nenhum download é realizado.')
    p.add_argument('--embedding-cache', type=Path, default=ROOT / 'runs/dataset_analysis_embeddings_cache_v01')
    p.add_argument('--skip-umap', action='store_true')
    p.add_argument('--mmd', action='store_true')
    p.add_argument('--skip-mosaics', action='store_true')
    p.add_argument('--no-reference-check', action='store_true', help='Ignora a comparação com totais de referência v01.')
    p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Gera uma figura por representação.')
    p.add_argument('--revision-pilot', action='store_true', help='Gera amostras dos refinamentos da Rev. 02 no escopo Generic.')
    return p


def parse_args(argv):
    p = cli_parser()
    args = p.parse_args(argv)
    for name in ('datasets', 'representations', 'resolutions', 'formats'):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            p.error(f'--{name} contém entradas duplicadas')
    if not 2 <= args.grid_size <= 200 or args.dpi <= 0 or not 0 <= args.seed <= 2**31-21:
        p.error('Grade entre 2 e 200, DPI positivo e seed entre 0 e 2147483627 são necessários')
    if any(value != 'original' and (not value.isascii() or not value.isdecimal() or int(value) < 1)
           for value in args.resolutions):
        p.error('--resolutions aceita original e dimensões inteiras positivas')
    args.resolutions = [r if r == 'original' else int(r) for r in args.resolutions]
    if len(args.resolutions) != len(set(args.resolutions)):
        p.error('--resolutions contém dimensões equivalentes')
    args.datasets = tuple(d for d in DATASETS if d in args.datasets)
    args.representations = tuple(rep for rep in REPS if rep in args.representations)
    if args.revision_pilot:
        args.pilot = True
        args.annotation_mode = 'generic'
    if args.embeddings and ('03.5' not in args.representations or args.pilot):
        p.error('--embeddings requer 03.5 sem --pilot')
    if args.qualitative_notes and (args.pilot or args.skip_mosaics or '03.5' not in args.representations):
        p.error('--qualitative-notes requer 03.5 com pranchas habilitadas')
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False)+'\n',
                    encoding='utf-8')


def preprocessing(inventory, args):
    parameters = dict(
        simulation=args.resize_policy,
        resize_description=(
            'Redimensionamento do lado longo da BaseDataset, Ultralytics 8.4.216: ceil por eixo limitado ao alvo, '
            'inclui ampliação. Padding centrado calculado com round(delta/2 ± 0.1).'
            if args.resize_policy == 'long-side' else
            'LetterBox direto: escala min(alvo/lado longo, 1), round por eixo e padding centrado.'
        ),
        simulated_resolutions=args.resolutions,
        interpretation='Geometria determinística sem augmentations. Batches retangulares e transformações de treino '
                       'podem alterar o tensor efetivo. A análise não avalia detectores em várias resoluções.',
    )
    if args.training_config:
        inventory.hash(args.training_config)
        yaml_data = yaml.safe_load(args.training_config.read_text(encoding='utf-8-sig'))
        parameters['training_config'] = {k: yaml_data.get(k) for k in ('imgsz', 'rect', 'multi_scale', 'scale',
                                                                        'translate', 'degrees', 'mosaic', 'batch')}
    return parameters


def report(out, inventory, summary, geometry, embedding_details):
    tests = summary[summary.dataset.str.startswith('test_')]
    synthetic = summary.loc[summary.dataset == 'test_synthetic', 'instances_per_image']
    synthetic_note = ''
    if len(synthetic) and pd.notna(synthetic.iloc[0]):
        synthetic_note = f'A densidade média observada em Test Synthetic foi {pt_number(synthetic.iloc[0])} instâncias por imagem. '
        comparators = tests[(tests.dataset != 'test_synthetic') & tests.instances_per_image.notna()]
        if len(comparators):
            other = ', '.join(f'{DATASETS[r.dataset][0]} {pt_number(r.instances_per_image)}' for r in comparators.itertuples())
            synthetic_note += f'Nos outros testes selecionados, as médias foram {other}. '
        synthetic_note += 'Esse contraste é descritivo. A atribuição de efeitos sobre o detector exige análise própria.\n\n'
    write_json(out.root / 'data_provenance.json', dict(
        files={str(path): sha for path, sha in sorted(inventory.files.items())},
        original_image_count=len(inventory.photos), annotation_id='Número da linha no arquivo YOLO de referência',
        geometry=geometry, embedding=embedding_details,
    ))
    write_json(out.root / 'generation_config.json', dict(
        arguments=vars(out.args), generation=out.root.name, status='parcial' if out.partial else 'completa',
        software=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                      matplotlib=matplotlib.__version__, opencv=cv2.__version__),
        visual=dict(longest_side=512, dark_l_below=20, light_l_above=80, entropy_bins=100,
                    canny=[100, 200], canny_L2=True, laplacian_ksize=1,
                    palette=dict(k=8, seed=out.args.seed, pixels_per_image=512, fit_max_images_per_domain=40,
                                 kmeans_attempts=3, iterations=60, tolerance=.05)),
        spatial_equal_subsampling_seeds=list(range(out.args.seed, out.args.seed+10)),
        quartiles='interpolação linear', std_ddof=1,
    ))
    (out.root / 'README.md').write_text(
        '# Boccia Vision — Representação 03\n\n'
        'O manifesto define a seleção. Hybrid reutiliza imagens de Real e Synthetic e não constitui uma amostra '
        'independente. As contagens de cada cenário são apresentadas separadamente. '
        f'{BLUE_NOTE}\n\n'
        f'{synthetic_note}'
        'Estatísticas descritivas com DP amostral e quantis de interpolação linear. As faixas de frequência têm '
        'larguras diferentes. Análises inferenciais exigiriam tratamento da dependência entre grupos. '
        'As caixas seguem a taxonomia lida no YAML e as coordenadas da imagem, com origem superior esquerda. '
        'Arquivos COCO não são necessários quando as anotações YOLO verificadas e o manifesto estão disponíveis. '
        'O índice da anotação é a linha do YOLO, e não o ID do COCO.\n\n'
        'Espaço: H = −Σ p log(p)/log(células); ocupação = 100 × células não vazias/células. '
        'O peso 1/n normaliza a soma por imagem positiva. Mapas percentuais dividem a soma dos pesos em cada célula '
        'pelo número de imagens positivas e multiplicam por 100. Nos mapas logarítmicos, cinza indica célula vazia '
        'ou sem dados. Imagens negativas ficam na tabela. As grades compartilham '
        'limites dentro de cada prancha. As subamostras têm o menor n positivo encontrado entre os conjuntos e '
        'usam sorteios sem reposição. O resumo das dez repetições indica média e DP amostral. Entropia, ocupação '
        'e coordenadas descrevem a imagem em seu referencial de pixels.\n\n'
        f'{geometry["resize_description"]} {geometry["interpretation"]} '
        'Dimensão equivalente é sqrt(largura × altura). As categorias de pixels são específicas do estudo. '
        'O aspecto e a área relativa são medidos sobre a imagem original.\n\n'
        'Visual: RGB sem padding, lado longo 512 e proporção preservada. INTER_AREA ao reduzir e INTER_LINEAR ao ampliar. '
        'L* CIELAB OpenCV em [0,100]; percentis 5/50/95, proporções L* < 20 e L* > 80. HSV usa saturação em [0,1], '
        'expressa em porcentagem. Entropia de L* é Shannon em bits com 100 bins. Canny usa cinza 8-bit, 100/200 e L2. '
        'Variância do Laplaciano discreto usa cinza 8-bit e ksize=1. Colorfulness = hypot(DP(R−G), '
        'DP((R+G)/2−B)) + 0,3 × hypot(média(R−G), média((R+G)/2−B)), RGB 0–255. '
        'DP de pixels é populacional. As métricas visuais descrevem aparência e textura.\n\n'
        'Paleta: K-means compartilhado em CIELAB, 8 centros, até 40 imagens por domínio de treino '
        'e 512 pixels por imagem. As imagens Hybrid não entram novamente no ajuste. O percentual corresponde ao '
        'mesmo número amostrado de pixels em cada imagem. Pranchas intencionais indicam o critério; o sorteio é '
        'estratificado por domínio. Nomes abreviados nas pranchas mantêm o nome integral no CSV. Os recortes '
        'ampliados preservam o contexto das pranchas originais e registram a anotação e os limites em pixels. '
        'Notas qualitativas dependem de observações documentadas fornecidas via CLI.\n\n'
        'Embeddings, quando habilitados, são da ResNet-18 congelada. A PCA e o UMAP ajustam apenas o treino '
        'único e projetam avaliações. Distâncias no UMAP são exploratórias. MMD opcional usa embeddings originais, '
        'kernel RBF e amostras balanceadas Real/Synthetic. As repetições são descritivas e não tratam as '
        'imagens correlacionadas como replicações inferenciais.\n',
        encoding='utf-8',
    )


def main(argv=None):
    args = parse_args(argv)
    cv2.setNumThreads(2)
    blockers = embedding_requirements(args)
    inventory = scan(args)
    images, boxes, summary, coverage = tables(inventory, args.datasets)
    if not args.no_reference_check:
        check_references(inventory, images, summary, args.datasets)
    geometry = preprocessing(inventory, args)
    if args.qualitative_notes:
        inventory.hash(args.qualitative_notes)
        qualitative = pd.read_csv(args.qualitative_notes, dtype=str, keep_default_na=False)
        require('image' in qualitative and not qualitative.image.duplicated().any()
                and set(qualitative.image) <= set(inventory.photos), 'Notas qualitativas com IDs ausentes ou duplicados')
    partial = any(issue['severity'] == 'erro' for issue in inventory.issues)
    status = 'parcial' if partial else 'completa'
    print(f'Cobertura {status} · {len(inventory.photos)} imagens originais verificadas · {len(inventory.files)} caminhos com SHA-256')
    for row in summary.itertuples():
        subset = coverage[coverage.dataset == row.dataset]
        print(f'{row.dataset}: {row.images}/{len(subset)} imagens, {row.instances} instâncias · '
              f'Real={row.real}, Synthetic={row.synthetic} · Generic={subset.generic.sum()}, Color={subset.color.sum()}')
    for issue in inventory.issues[:25]:
        print(f'{issue["severity"].upper()} {issue["dataset"]}/{issue["image"]} · {issue["category"]}: {issue["detail"]}')
    if len(inventory.issues) > 25:
        print(f'{len(inventory.issues)-25} ocorrência(s) adicional(is); disponíveis no CSV após geração parcial.')
    for blocker in blockers:
        print(f'PENDENTE: {blocker}')
    print(f'Saídas previstas em {args.output}/<geração> · ' + ', '.join(REPS[rep] for rep in args.representations))
    print(f'Formatos: {", ".join(args.formats)} · tabelas de cobertura, validação, dados e procedência')
    if blockers or (partial and not args.allow_partial):
        return 1
    if args.dry_run:
        print('Dry-run concluído. Nenhum arquivo gerado.')
        return 0
    require(len(images), 'Nenhuma imagem com anotação verificada')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target = args.output / stamp
    target.mkdir(parents=True, exist_ok=False)
    for directory in (*REPS.values(), 'tables', 'presentation'):
        (target / directory).mkdir()
    print(f'Geração: {target}', flush=True)
    out = Output(target, args, coverage, partial)
    basic_names = ['density_statistics', 'bbox_statistics', 'spatial_statistics', 'visual_statistics', 'mosaic_selection']
    for name in basic_names:
        out.csv(name, pd.DataFrame(columns=['dataset', 'n'] if name != 'mosaic_selection' else ['board', 'image']))
    out.csv('coverage', coverage)
    out.csv('validation_issues', pd.DataFrame(inventory.issues, columns=['dataset', 'image', 'category', 'detail', 'severity']))
    sources = images.groupby(['dataset', 'domain', 'source_group', 'group'], sort=False).agg(
        images=('image', 'size'), instances=('instances', 'sum')).reset_index()
    class_data = classes(images, boxes, args.datasets)
    out.csv('dataset_summary', summary)
    out.csv('source_groups_summary', sources)
    out.csv('class_distribution', class_data)
    dimensions = bbox_dimensions(boxes, args.resolutions, args.resize_policy)
    out.csv('bbox_instances', dimensions)
    optional = None
    try:
        visual, samples = visual_data(inventory, images, args.seed) if '03.5' in args.representations else (images, {})
        out.csv('image_statistics', visual)
        if '03.1' in args.representations:
            composition(out, summary, sources, class_data)
        if '03.2' in args.representations:
            density(out, images)
        if '03.3' in args.representations:
            spatial(out, images, boxes)
        if '03.4' in args.representations:
            bbox_analysis(out, dimensions)
        if '03.5' in args.representations:
            visual_figures(out, visual, samples)
            if not args.skip_mosaics and (not args.pilot or args.revision_pilot):
                mosaics(out, inventory, visual, dimensions)
            if args.embeddings:
                optional = embeddings(out, inventory, images)
        report(out, inventory, summary, geometry, optional)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        write_json(target / 'errors.json', [{'error': str(exc)}])
        raise
    pd.DataFrame(out.index).to_csv(target / 'figure_index.csv', index=False)
    write_json(target / 'errors.json', [])
    print(f'{len(out.index)} arquivos de figura indexados.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except DATA_ERRORS as exc:
        sys.exit(f'ERRO: {exc}')
