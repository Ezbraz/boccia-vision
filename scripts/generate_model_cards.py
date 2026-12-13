"""Gera fichas A4 do experimento v01 a partir dos artefatos registrados."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from io import BytesIO
from textwrap import wrap
import math
from pathlib import Path, PureWindowsPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v01'
LAYOUT_VERSION = 'V04'
MODES = ('generic', 'color')
SOURCES = {'real': ('Real', '#2563EB'), 'synthetic': ('Synthetic', '#D97706'),
           'hybrid': ('Hybrid', '#0D9488')}
AUGS = ('off', 'on')
SEEDS = (42, 123, 2026, 13, 18)
TESTS = {'test_real': 'Test Real', 'test_p1p2': 'Test P1P2',
         'test_synthetic': 'Test Synthetic', 'test_blue': 'Test Blue*'}
AP = ('metrics/mAP50(B)', 'metrics/mAP50-95(B)')
TRAIN_METRICS = ('metrics/precision(B)', 'metrics/recall(B)', *AP)
OPERATING = ('precision_at_conf', 'recall_at_conf', 'f1_at_conf')
TEST_METRICS = (*OPERATING, 'map50_baseline', 'map50_95_baseline')
SETTINGS = ('imgsz', 'batch', 'patience', 'optimizer', 'lr0', 'epochs')
CURVES = {'BoxP_curve.png': 'Precisão × Confiança', 'BoxR_curve.png': 'Recall × Confiança',
          'BoxF1_curve.png': 'F1-score × Confiança', 'BoxPR_curve.png': 'Precisão × Recall'}
SOURCE_LABELS = {'real': 'real', 'synthetic': 'sintético', 'hybrid': 'híbrido'}
AUG_LABELS = {'off': 'sem aumento de dados', 'on': 'com aumento de dados'}
MODE_LABELS = {'generic': 'Detecção genérica', 'color': 'Detecção por cor'}
TEST_LABELS = {'test_real': 'Teste real', 'test_p1p2': 'Teste da partida local',
               'test_synthetic': 'Teste sintético', 'test_blue': 'Teste de variação de aparência*'}
MATCHING = 'ultralytics_8_4_216_confidence_greedy_v1'
APPENDICES = {'generic': 'Apendice_A_Generic.pdf', 'color': 'Apendice_B_Color.pdf'}
MATRIX_TRANSCRIPTIONS = ROOT / 'experiments/v01/generic_original_confusion_matrices.csv'
MATRIX_ORIENTATION = 'predicted_rows_reference_columns'
MAP_GAP_LEGEND = (
    'Δ mAP = mAP50 − mAP50–95. Diferença em pontos percentuais entre o desempenho no IoU de 0,50\n'
    'e o desempenho médio sob limiares de IoU progressivamente mais rigorosos.'
)


@lru_cache(maxsize=None)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        names = [name.strip() for name in reader.fieldnames or []]
        if not names or len(names) != len(set(names)):
            raise ValueError(f'Cabeçalho inválido: {path}')
        reader.fieldnames = names
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'Linha CSV incompleta: {path}:{reader.line_num}')
            rows.append({key: value.strip() for key, value in row.items()})
        return rows


def read_json(path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, *, fraction=False):
    result = float(value)
    check(math.isfinite(result) and (not fraction or 0 <= result <= 1), f'Valor inválido: {value}')
    return result


def count(value):
    result = number(value)
    check(result >= 0 and result.is_integer(), f'Contagem inválida: {value}')
    return int(result)


def same(actual, expected, field):
    if isinstance(expected, (float, int)):
        check(math.isclose(number(actual), expected, rel_tol=0, abs_tol=1e-10),
              f'{field}: {actual} difere de {expected}')
    else:
        check(str(actual) == str(expected), f'{field}: {actual} difere de {expected}')


def fingerprint(value):
    check(isinstance(value, str) and len(value) == 64 and set(value) <= set('0123456789abcdef'),
          f'Fingerprint inválido: {value}')
    return value


def load_history(path, *, allow_gaps=False):
    history = []
    for row in read_csv(path):
        record = {key: number(value, fraction=key in TRAIN_METRICS) if value else None
                  for key, value in row.items() if key in ('epoch', 'time', *TRAIN_METRICS)
                  or (key.startswith(('train/', 'val/')) and key.endswith('_loss'))}
        record['epoch'] = count(row['epoch'])
        history.append(record)
    epochs = [r['epoch'] for r in history]
    check(epochs and epochs[0] > 0 and epochs == sorted(set(epochs))
          and (allow_gaps or epochs == list(range(1, len(history) + 1))),
          'Épocas duplicadas, fora de ordem ou incompletas em results.csv')
    timed = [r['time'] for r in history if r.get('time') is not None]
    check(timed == sorted(timed) and all(t >= 0 for t in timed), 'Tempo acumulado inválido')
    return history


def peak_epoch(history):
    return max((r for r in history if r.get(AP[1]) is not None), key=lambda r: r[AP[1]], default={})


def dataset_counts(rows, source):
    groups = defaultdict(lambda: [0, 0])
    seen = defaultdict(set)
    for row in rows:
        selected = row[f'train_{source}']
        check(selected in ('0', '1'), 'Indicador de seleção inválido no manifesto')
        role = row['role']
        if selected == '1':
            check(role == 'pool', 'Imagem selecionada para treino fora do pool')
            role = 'train'
        if role not in ('train', 'val', *TESTS):
            continue
        name = row['output_name']
        check(name and name not in seen[role], f'Imagem ausente ou duplicada no manifesto: {role}/{name}')
        seen[role].add(name)
        groups[role][0] += 1
        groups[role][1] += count(row['annotations'])
    return dict(groups)


def indexed_csv(path, keys, *, kinds=None):
    index = {}
    for row in read_csv(path):
        if kinds is not None and row['threshold_type'] not in kinds:
            continue
        key = tuple(row[k] for k in keys)
        check(key not in index, f'Resultado duplicado para {key} em {path}')
        index[key] = row
    return index


@dataclass
class Card:
    path: Path
    mode: str
    source: str
    augmentation: str
    seed: int
    settings: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    peak: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    tests: dict = field(default_factory=dict)
    assets: dict = field(default_factory=dict)
    original_matrix: dict = field(default_factory=dict)
    files: set = field(default_factory=set)
    missing: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    architecture: str = ''
    weights_hash: str | None = None
    manifest_hash: str | None = None
    epochs: int | None = None
    total: float | None = None

    @property
    def name(self):
        return self.path.name

    @property
    def status(self):
        if self.conflicts:
            return 'Conflito'
        return 'Preliminar' if self.missing else 'Completa'

    def load(self, path, reader):
        self.files.add(path)
        return reader(path)

    def identity(self, row):
        for key in ('run', 'mode', 'source', 'augmentation', 'seed'):
            expected = self.name if key == 'run' else getattr(self, key)
            if key in ('mode', 'run') and key not in row:
                continue
            same(row[key], expected, key)

    def evaluation_identity(self, row):
        self.identity(row)
        if self.weights_hash is not None:
            same(row['weights_sha256'], self.weights_hash, 'SHA-256 do checkpoint')
        same(row['manifest_sha256'], self.manifest_hash, 'SHA-256 do manifesto')
        fingerprint(row['weights_sha256'])
        fingerprint(row['manifest_sha256'])


def validate_scores(row):
    tp, fp, fn = (count(row[k]) for k in ('tp', 'fp', 'fn'))
    same(row['gt_instances'], tp + fn, 'instâncias GT')
    for key, numerator, denominator in zip(OPERATING, (tp, tp, 2 * tp), (tp + fp, tp + fn, 2 * tp + fp + fn)):
        if denominator:
            same(number(row[key], fraction=True), numerator / denominator, key)
        else:
            check(row[key] == '', f'{key} indefinido para denominador zero')


def load_training(card, *, allow_epoch_gaps=False, include_assets=True):
    job = card.load(card.path / 'job.json', read_json)
    card.identity(job)
    same(job['mode'], card.mode, 'taxonomia')
    args = card.load(card.path / 'args.yaml', lambda p: yaml.safe_load(p.read_text(encoding='utf-8-sig')))
    completed = card.load(card.path / 'completed.json', read_json)
    same(args['name'], card.name, 'nome em args.yaml')
    same(args['seed'], card.seed, 'seed em args.yaml')
    if 'run' in completed:
        same(completed['run'], card.name, 'nome em completed.json')
    check(PureWindowsPath(args['data']).parts[-3:-1] == (card.mode, card.source),
          'args.yaml aponta para outra taxonomia ou origem')
    same(PureWindowsPath(args['model']).name, PureWindowsPath(job['weights']).name, 'checkpoint inicial')
    card.architecture = PureWindowsPath(args['model']).stem.upper()
    for key in SETTINGS:
        card.settings[key] = args.get(key)
        if key in job.get('train_args', {}):
            same(args.get(key), job['train_args'][key], key)
        if card.settings[key] is None:
            card.missing.append(f'Configuração: {key}')
    if card.settings['optimizer'] == 'auto':
        card.settings['optimizer'] = None
        card.settings['lr0'] = None
        card.missing.append('Otimizador e LR efetivos indisponíveis')
    card.epochs = count(completed['epochs_completed'])
    check(card.epochs > 0, 'Treinamento sem épocas executadas')
    same(job['manifest_sha256'], card.manifest_hash, 'SHA-256 do manifesto do treinamento')
    check(card.settings['epochs'] is None or card.epochs <= count(card.settings['epochs']),
          'Épocas executadas acima do planejado')
    path = card.path / 'results.csv'
    if path.is_file():
        card.history = card.load(path, lambda p: load_history(p, allow_gaps=allow_epoch_gaps))
        same(card.history[-1]['epoch'], card.epochs, 'épocas executadas')
        if 'last_epoch' in completed:
            same(completed['last_epoch'], card.history[-1]['epoch'], 'última época')
        card.total = card.history[-1].get('time')
    else:
        card.missing.append('results.csv')
    card.peak = peak_epoch(card.history)
    if card.total is None:
        card.missing.append('Tempo acumulado no results.csv')
    for key in TRAIN_METRICS:
        if card.peak.get(key) is None:
            card.missing.append(f'Época de referência: {key}')
    if not any(value is not None for row in card.history for key, value in row.items() if key.endswith('_loss')):
        card.missing.append('Losses de treino e validação')
    weights = card.path / 'weights/best.pt'
    if weights.is_file():
        card.weights_hash = card.load(weights, sha)
    else:
        card.missing.append('Checkpoint best.pt para verificação')
    initial = Path(job['weights'])
    if initial.is_file() and job.get('initial_weights_sha256'):
        same(card.load(initial, sha), job['initial_weights_sha256'], 'SHA-256 do checkpoint inicial')
    for document in (job, completed):
        for filename, fields in ((path, ('results_sha256', 'results_csv_sha256')),
                                 (weights, ('weights_sha256', 'best_sha256', 'best_pt_sha256'))):
            for key in fields:
                if key in document and filename.is_file():
                    same(document[key], sha(filename), key)
    if not include_assets:
        return
    for name in (*CURVES, 'confusion_matrix.png'):
        asset = card.path / name
        if asset.is_file():
            card.assets[name] = asset
            card.files.add(asset)
        elif name != 'confusion_matrix.png' or card.mode != 'generic':
            card.missing.append(name)


def read_absolute_matrix(path):
    rows = read_csv(path)
    check(len(rows) == 2 and all(set(row) == {'predicted_true', 'ball', 'background'} for row in rows),
          'Use a matriz absoluta com colunas predicted_true, ball, background')
    check([row['predicted_true'] for row in rows] == ['ball', 'background'],
          'Orientação inválida na matriz original: linhas preditas devem ser ball, background')
    check(rows[1]['background'] in ('', '—', '0'), 'Célula fundo/fundo inválida')
    return dict(tp=count(rows[0]['ball']), fp=count(rows[0]['background']), fn=count(rows[1]['ball']))


def load_original_matrix(card, transcription_path, transcriptions):
    image = card.assets.get('confusion_matrix.png')
    numeric = card.path / 'confusion_matrix.csv'
    card.notes.append('Matriz original: confiança e IoU de pareamento indisponíveis.')
    if numeric.is_file():
        counts = card.load(numeric, read_absolute_matrix)
        method, source = 'numeric_absolute_csv', numeric
    else:
        row = transcriptions.get((card.name,))
        if not row or row.get('status') != 'verified' or image is None:
            card.missing.append('Matriz original: contagens sem conferência verificável')
            return
        card.files.add(transcription_path)
        check((ROOT / row['image_path']).resolve() == image.resolve(), 'Imagem registrada não pertence ao modelo')
        same(sha(image), fingerprint(row['image_sha256']), 'SHA-256 da imagem da matriz original')
        same(row['orientation'], MATRIX_ORIENTATION, 'Orientação da matriz original')
        same(row['verification'], 'visual_png_absolute', 'Conferência da transcrição')
        counts = {key: count(row[key]) for key in ('tp', 'fp', 'fn')}
        method, source = row['verification'], transcription_path
    if 'val' in card.counts:
        same(counts['tp'] + counts['fn'], card.counts['val'][1], 'Instâncias GT da matriz original')
    card.original_matrix = dict(run=card.name, image_path=str(image or ''),
                                image_sha256=sha(image) if image else '', **counts,
                                status='verified', orientation=MATRIX_ORIENTATION, verification=method,
                                source=str(source), source_sha256=sha(source))


def choose_row(candidates, fields):
    """Aceita cópias consistentes entre fontes. Duplicatas internas são rejeitadas na leitura."""
    if not candidates:
        return {}
    first, first_path = candidates[0]
    for row, path in candidates[1:]:
        for key in fields:
            try:
                left = first[key]
                same(row[key], number(left) if key in NUMERIC_AUDIT and left != '' else left, key)
            except (KeyError, ValueError) as exc:
                raise ValueError(f'Resultados conflitantes em {first_path} e {path}: {exc}') from exc
    return first


NUMERIC_AUDIT = {*TEST_METRICS, 'seed', 'images', 'gt_instances', 'confidence', 'optimal_conf',
                 'f1_curve_peak', 'validation_optimal_conf', 'tp', 'fp', 'fn', 'match_iou',
                 'nms_iou', 'max_det', 'imgsz'}
LINK_FIELDS = ('run', 'source', 'augmentation', 'seed', 'weights_sha256', 'manifest_sha256',
               'validation_fingerprint', 'images', 'gt_instances', 'confidence', 'tp', 'fp', 'fn',
               *OPERATING, 'match_iou', 'nms_iou', 'max_det', 'imgsz', 'ultralytics')
VAL_KINDS = ('optimal', 'fixed+optimal')
TEST_KINDS = ('validation_optimal',)


def candidates_from(card, paths, keys, key, kinds):
    candidates = []
    for path in paths:
        if path.is_file():
            index = indexed_csv(path, keys, kinds=kinds)
            if key in index:
                card.files.add(path)
                candidates.append((index[key], path))
    return candidates


def load_validation(card, batches, consolidated):
    candidates = []
    for path, index in consolidated:
        if (card.name,) in index:
            card.files.add(path)
            candidates.append((index[(card.name,)], path))
    for batch in batches:
        candidates.extend(candidates_from(card, [batch / card.name / 'summary.csv'],
                                          ('run',), (card.name,), VAL_KINDS))
    row = choose_row(candidates, (*LINK_FIELDS, 'optimal_conf', 'f1_curve_peak', 'split', 'device'))
    if not row:
        card.missing.append('Auditoria operacional de validação')
        return
    card.evaluation_identity(row)
    same(row['split'], 'val', 'split')
    same(row['imgsz'], card.settings['imgsz'], 'resolução da auditoria de validação')
    fingerprint(row['validation_fingerprint'])
    same(row['confidence'], number(row['optimal_conf'], fraction=True), 'limiar selecionado')
    number(row['f1_curve_peak'], fraction=True)
    validate_scores(row)
    if 'val' in card.counts:
        for field_name, expected in zip(('images', 'gt_instances'), card.counts['val']):
            same(row[field_name], expected, field_name)
    row = dict(row)
    for _, path in candidates:
        if path.parent.name != card.name:
            continue
        config = path.parent.parent / 'audit_config.json'
        if config.is_file():
            parameters = card.load(config, read_json)
            for key in ('imgsz', 'match_iou', 'nms_iou', 'max_det', 'device'):
                if key in parameters:
                    same(row[key], parameters[key], key)
        meta = path.parent / 'metadata.json'
        if meta.is_file():
            metadata = card.load(meta, read_json)
            for key in ('run', 'weights_sha256', 'manifest_sha256', 'validation_fingerprint',
                        'optimal_conf', 'f1_curve_peak'):
                same(metadata[key], number(row[key]) if key in NUMERIC_AUDIT else row[key], key)
        curve = path.parent / 'f1_curve.csv'
        if curve.is_file():
            points = card.load(curve, read_csv)
            peak = max(points, key=lambda point: number(point['f1_smoothed'], fraction=True))
            same(peak['f1_smoothed'], number(row['f1_curve_peak']), 'pico suavizado')
            confidence = number(peak['confidence'], fraction=True)
            same(max(.001, confidence), number(row['optimal_conf']), 'limiar da curva suavizada')
            if 'peak_confidence' in row:
                same(confidence, row['peak_confidence'], 'pico de confiança entre lotes')
            row['peak_confidence'] = confidence
    if 'peak_confidence' not in row and number(row['optimal_conf']) > .001:
        row['peak_confidence'] = number(row['optimal_conf'])
    if 'peak_confidence' not in row:
        card.missing.append('Confiança exata do pico suavizado')
    card.validation = row


def load_test(card, test, cpu, independent, config, consolidated):
    key = (card.name, test)
    cpu_path, cpu_rows = cpu
    reference = cpu_rows.get(key)
    if reference:
        card.files.add(cpu_path)
        card.evaluation_identity(reference)
        fingerprint(reference['test_sha256'])
        same(reference['epochs_completed'], card.epochs, 'épocas na referência CPU')
        if test in card.counts:
            same(reference['images'], card.counts[test][0], 'imagens na referência CPU')
    path = independent / card.name / test / 'summary_confidence.csv'
    completion = path.parent / 'completed.json'
    candidates = []
    provenance = {}
    if completion.is_file():
        provenance = card.load(completion, read_json)['provenance']
        candidates.extend(candidates_from(card, [path], ('run', 'test'), key, TEST_KINDS))
        check(candidates, f'Resultado individual concluído sem linha validation_optimal: {path}')
    summary_path, summary_rows = consolidated
    if key in summary_rows:
        card.files.add(summary_path)
        candidates.append((summary_rows[key], summary_path))
    if not candidates:
        card.missing.append(f'{TESTS[test]}: auditoria independente corrigida')
        return
    check(not config or config.get('matching_algorithm') == MATCHING,
          f'{TESTS[test]}: configuração de auditoria independente legada ou desconhecida')
    if config:
        card.files.add(independent / 'audit_config.json')
        if cpu_path.is_file() and config.get('test_summary_sha256'):
            same(config['test_summary_sha256'], sha(cpu_path), 'SHA-256 do resumo CPU')
    for row, source in candidates:
        algorithm = row.get('matching_algorithm') or (provenance.get('matching_algorithm') if source == path else None)
        check(algorithm == MATCHING, f'{TESTS[test]}: auditoria independente legada ou desconhecida em {source}')
    row = choose_row(candidates, (*LINK_FIELDS, 'test', 'test_sha256', 'validation_optimal_conf', *TEST_METRICS))
    card.evaluation_identity(row)
    fingerprint(row['test_sha256'])
    fingerprint(row['validation_fingerprint'])
    if provenance:
        for name in ('run', 'test', 'weights_sha256', 'manifest_sha256', 'test_sha256',
                     'validation_fingerprint', 'validation_optimal_conf', 'matching_algorithm'):
            expected = number(row[name]) if name in NUMERIC_AUDIT else row.get(name, MATCHING)
            same(provenance[name], expected, name)
    if reference:
        same(row['test_sha256'], reference['test_sha256'], 'fingerprint do teste CPU')
    else:
        card.notes.append(f'{TESTS[test]}: sem fingerprint de referência CPU')
    if not card.validation:
        card.missing.append(f'{TESTS[test]}: limiar de validação sem confirmação')
        return
    same(row['validation_fingerprint'], card.validation['validation_fingerprint'], 'fingerprint da validação')
    for name in ('imgsz', 'match_iou', 'nms_iou', 'max_det', 'ultralytics'):
        other = card.validation[name]
        same(row[name], number(other) if name in NUMERIC_AUDIT else other, name)
    for name in ('confidence', 'validation_optimal_conf'):
        same(row[name], number(card.validation['optimal_conf']), 'limiar selecionado na validação')
    if test in card.counts:
        for field_name, expected in zip(('images', 'gt_instances'), card.counts[test]):
            same(row[field_name], expected, field_name)
    validate_scores(row)
    for name in TEST_METRICS[-2:]:
        number(row[name], fraction=True)
    card.tests[test] = row


def selected_cards(args):
    return [
        Card(args.runs_dir / f'{mode}_{source}_aug_{aug}_seed{seed}', mode, source, aug, seed)
        for mode in MODES if args.mode in (mode, 'all')
        for source in SOURCES if source in args.sources
        for aug in AUGS if args.augmentation in (aug, 'both')
        for seed in SEEDS if seed in args.seeds
    ]


DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, yaml.YAMLError)


def scan_cards(args, *, allow_epoch_gaps=False, validation_csv=None, include_assets=True):
    cards = selected_cards(args)
    validation, independent = args.validation_audit_dir, args.independent_audit_dir
    batches = [validation, *sorted(p for p in validation.iterdir() if p.is_dir())] if validation.is_dir() else []
    validation_paths = [
        *([validation_csv] if validation_csv else []),
        *sorted(validation.glob('validation_thresholds*_v01.csv')),
        *(batch / 'summary_confidence.csv' for batch in batches),
    ]
    validation_paths = list(dict.fromkeys(validation_paths))
    try:
        transcription = getattr(args, 'matrix_transcriptions', MATRIX_TRANSCRIPTIONS)
        matrices = (indexed_csv(transcription, ('run',)) if include_assets
                    and any(c.mode == 'generic' for c in cards) and transcription.is_file() else {})
        manifest = read_csv(args.manifest) if args.manifest.is_file() else None
        validation_indexes = [(p, indexed_csv(p, ('run',), kinds=VAL_KINDS))
                              for p in validation_paths if p.is_file()]
        cpu_rows = indexed_csv(args.test_summary, ('run', 'test')) if args.test_summary.is_file() else {}
        summary = independent / 'summary_confidence.csv'
        corrected = indexed_csv(summary, ('run', 'test'), kinds=TEST_KINDS) if summary.is_file() else {}
        config_path = independent / 'audit_config.json'
        config = read_json(config_path) if config_path.is_file() else {}
        recorded = config.get('validation_csv_hashes', {})
        for path, _ in validation_indexes:
            for recorded_path, digest in recorded.items():
                if path.name == PureWindowsPath(recorded_path).name:
                    same(sha(path), digest, f'SHA-256 de {path.name}')
    except DATA_ERRORS as exc:
        for card in cards:
            card.conflicts.append(f'Fonte compartilhada: {exc}')
        return cards
    for card in cards:
        if not (card.path / 'completed.json').is_file():
            card.missing.append('Treinamento sem completed.json')
            continue
        try:
            if manifest is None:
                card.missing.append('Manifesto')
                # Sem o arquivo, preservar a identidade declarada e omitir as contagens.
                card.manifest_hash = fingerprint(read_json(card.path / 'job.json')['manifest_sha256'])
            else:
                card.manifest_hash = card.load(args.manifest, sha)
                card.counts = dataset_counts(manifest, card.source)
                for split in ('train', 'val', *TESTS):
                    if split not in card.counts:
                        card.missing.append(f'Manifesto: {split}')
            load_training(card, allow_epoch_gaps=allow_epoch_gaps, include_assets=include_assets)
            if include_assets and card.mode == 'generic':
                load_original_matrix(card, transcription, matrices)
        except FileNotFoundError as exc:
            card.missing.append(f'Artefato de treinamento: {exc.filename}')
        except DATA_ERRORS as exc:
            card.conflicts.append(f'Treinamento: {exc}')
        if not card.architecture or card.conflicts:
            continue
        try:
            load_validation(card, batches, validation_indexes)
        except DATA_ERRORS as exc:
            card.conflicts.append(f'Validação: {exc}')
        for test in TESTS:
            try:
                load_test(card, test, (args.test_summary, cpu_rows), independent, config, (summary, corrected))
            except DATA_ERRORS as exc:
                card.conflicts.append(f'{TESTS[test]}: {exc}')

    # Os fingerprints são comparáveis dentro da mesma taxonomia, entre origens,
    # seeds e regimes. A semântica dos labels difere entre Generic e Color.
    for mode in MODES:
        cohort = [card for card in cards if card.mode == mode and card.history]
        validation_fps = {
            row.get('validation_fingerprint', '') for _, index in validation_indexes for (name,), row in index.items()
            if name.startswith(mode + '_')
        }
        validation_fps.update(c.validation['validation_fingerprint'] for c in cohort if c.validation)
        if len(validation_fps) > 1:
            for card in cohort:
                card.conflicts.append('Fingerprints de validação incompatíveis na taxonomia')
        for test in TESTS:
            fingerprints = {
                row.get('test_sha256', '') for index in (cpu_rows, corrected) for (name, split), row in index.items()
                if name.startswith(mode + '_') and split == test
                and (index is cpu_rows or row.get('matching_algorithm') == MATCHING)
            }
            fingerprints.update(c.tests[test]['test_sha256'] for c in cohort if test in c.tests)
            if len(fingerprints) > 1:
                for card in cohort:
                    card.conflicts.append(f'{TESTS[test]}: fingerprints incompatíveis na taxonomia')
    return cards


def pct(value):
    return '—' if value is None or value == '' else f'{float(value):.2%}'.replace('.', ',')


def map_gap(peak):
    first, second = (peak.get(key) for key in AP)
    return None if first is None or second is None else (first-second)*100


def confusion_table(fig, center, data, border):
    ax = fig.add_axes([center-.185, .304, .37, .065])
    ax.set_axis_off()
    table = ax.table(cellText=[['Bola', data.get('tp', '—'), data.get('fp', '—')],
                               ['Fundo', data.get('fn', '—'), '—']],
                     colLabels=['Predição / referência', 'Bola', 'Fundo'], colWidths=[.50, .25, .25],
                     cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(border)
        cell.set_linewidth(.6)
        if row == 0 or column == 0:
            cell.set_facecolor('#F1F5F9')
    return table


def confusion_counts(data):
    return '   ·   '.join(f'{key.upper()} {data.get(key, "—")}' for key in ('tp', 'fp', 'fn'))


def shown(value):
    return '—' if value is None else str(value)


def duration(seconds):
    if seconds is None:
        return '—'
    minutes, remaining = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02d}:{minutes:02d}:{remaining:02d}'


def plot_history(fig, card, accent, loss_limits):
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    losses = sorted({key.split('/')[1] for row in card.history for key in row if key.endswith('_loss')})
    groups = [([(f'train/{key}', 'Treino'), (f'val/{key}', 'Validação')], key.removesuffix('_loss'))
              for key in losses]
    groups.append((list(zip(AP, ('mAP50', 'mAP50–95'))), 'mAP'))
    width = .885 / len(groups)
    epochs = [row['epoch'] for row in card.history]
    for i, (series, label) in enumerate(groups):
        ax = fig.add_axes([.064 + i * width, .590, width - .045, .063])
        for (key, title), color in zip(series, (accent, '#334155')):
            values = [row.get(key) for row in card.history]
            if any(value is not None for value in values):
                ax.plot(epochs, values, label=title, color=color, linewidth=1, zorder=3)
        if 'epoch' in card.peak:
            ax.axvline(card.peak['epoch'], color='#64748B', linestyle='--', linewidth=.65)
        last = max(2, count(card.settings.get('epochs') or card.epochs or 2))
        ax.set_xlim(1, last)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, prune='both'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        if label == 'mAP':
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        elif label in loss_limits:
            ax.set_ylim(*loss_limits[label])
        ax.set_title(label, fontsize=7, pad=3)
        ax.tick_params(labelsize=6, length=2, pad=2)
        ax.grid(axis='y', linewidth=.4, color='#CBD5E1')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=5.5, loc='best', handlelength=1, labelspacing=.18)


def show_image(fig, path, rect):
    from matplotlib.image import imread

    ax = fig.add_axes(rect)
    ax.set_axis_off()
    if path:
        ax.imshow(imread(path))
    else:
        ax.text(.5, .5, 'Imagem indisponível', ha='center', va='center', fontsize=7)


def card_title(card):
    return f'Modelo {SOURCE_LABELS[card.source]} {AUG_LABELS[card.augmentation]} - Semente {card.seed}'


def card_number(card):
    """Numeração estável mesmo em gerações parciais."""
    index = (tuple(SOURCES).index(card.source) * len(AUGS) + AUGS.index(card.augmentation)) * len(SEEDS)
    prefix = 'A' if card.mode == 'generic' else 'B'
    return f'{prefix}{index + SEEDS.index(card.seed) + 1:02d}'


def draw_card(card, generation_id, date, loss_limits):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig = Figure(figsize=(210 / 25.4, 297 / 25.4), facecolor='white')
    _, accent = SOURCES[card.source]
    ink, muted, border = '#0F172A', '#475569', '#CBD5E1'

    def label(x, y, value, size=8, *, color=ink, bold=False, align='left'):
        fig.text(x, y, value, size=size, color=color, weight='bold' if bold else 'normal',
                 ha=align, va='center', fontfamily='DejaVu Sans')

    def rule(y):
        fig.add_artist(Line2D([.05, .95], [y, y], transform=fig.transFigure, color=border, lw=.55))

    def section(y, title):
        rule(y + .013)
        label(.05, y, title, 9, color=accent, bold=True)

    fig.add_artist(Rectangle((.05, .968), .90, .004, color=accent, transform=fig.transFigure))
    label(.05, .951, 'A  Identificação', 8, color=accent, bold=True)
    label(.95, .960, card_number(card), 9, color=muted, bold=True, align='right')
    title = card_title(card)
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    size = 17
    available = fig.get_figwidth() * 72 * .89
    width = TextPath((0, 0), title, size=size,
                     prop=FontProperties(family='DejaVu Sans', weight='bold')).get_extents().width
    if width > available:
        size *= available / width
    label(.05, .925, title, size, bold=True)
    architecture = shown(card.architecture or None)
    if architecture.upper() == 'YOLO26S':
        architecture = 'YOLO26s'
    label(.05, .901, f'{architecture}   /   {MODE_LABELS[card.mode]}   /   Experimento {VERSION.upper()}', 9)

    section(.873, 'B  Configuração e caracterização')
    executed, selected = card.epochs, card.peak.get('epoch')
    args = card.settings
    resolution = args.get('imgsz')
    resolution = ' × '.join(map(str, resolution)) if isinstance(resolution, list) else shown(resolution)
    training, validation = (card.counts.get(split, (None, None)) for split in ('train', 'val'))
    rows = (
        (f'Resolução  {resolution} px', f'Batch  {shown(args.get("batch"))}', f'Patience  {shown(args.get("patience"))}'),
        (f'Otimizador  {shown(args.get("optimizer"))}', f'LR inicial  {shown(args.get("lr0"))}',
         f'Épocas  {shown(executed)} / {shown(args.get("epochs"))}'),
        (f'Melhor época  {shown(selected)}', f'Tempo total  {duration(card.total)}',
         f'Tempo/época  {duration(card.total / executed if card.total is not None and executed else None)}'),
    )
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            label(.05 + j * .30, .853 - i * .016, value)
    label(.05, .804, f'Treino  {shown(training[0])} imagens · {shown(training[1])} instâncias')
    label(.50, .804, f'Validação  {shown(validation[0])} imagens · {shown(validation[1])} instâncias')

    section(.779, 'C  Indicadores de desempenho')
    names = ('Precisão', 'Recall', 'mAP50', 'mAP50–95', 'Δ mAP', 'F1-score suavizado', 'Limiar de validação')
    metrics = [card.peak.get(key) for key in TRAIN_METRICS]
    difference = map_gap(card.peak)
    gap = '—' if difference is None else f'{difference:.2f}'.replace('.', ',') + ' p.p.'
    values = [*(pct(v) for v in metrics), gap, pct(card.validation.get('f1_curve_peak')),
              pct(card.validation.get('optimal_conf'))]
    for i, (title, value) in enumerate(zip(names, values)):
        x = .05 + i * .90 / len(names)
        label(x, .756, value, 12, bold=True)
        label(x, .739, title, 7, color=muted)
    label(.05, .723, 'Precisão, recall e mAP na melhor época. F1-score suavizado e limiar de validação vêm da auditoria de validação.',
          7, color=muted)

    label(.05, .704, MAP_GAP_LEGEND, 7, color=muted)
    section(.676, 'D  Evolução do treinamento')
    plot_history(fig, card, accent, loss_limits)
    label(.95, .569, 'Épocas registradas · linha tracejada na melhor mAP50–95', 6.5, color=muted, align='right')

    section(.548, 'E  Curvas de desempenho')
    for i, (filename, title) in enumerate(CURVES.items()):
        x = .05 + i * .226
        label(x + .107, .528, title, 6.8, bold=True, align='center')
        show_image(fig, card.assets.get(filename), [x, .421, .214, .098])

    section(.402, 'F  Matrizes de confusão absolutas')
    label(.265, .382, 'Original do treinamento', 8, bold=True, align='center')
    label(.735, .382, 'Validação com limiar individual', 8, bold=True, align='center')
    original = card.original_matrix
    if card.mode == 'generic':
        confusion_table(fig, .265, original, border)
        label(.265, .291, confusion_counts(original), 7, align='center')
        label(.265, .275, 'Confiança e IoU originais não verificáveis', 7, color=muted, align='center')
        if not original:
            label(.265, .260, 'Contagens originais pendentes de conferência', 6.7, color=muted, align='center')
    else:
        show_image(fig, card.assets.get('confusion_matrix.png'), [.085, .272, .36, .103])
        label(.265, .263, 'Confiança, IoU e métricas derivadas indisponíveis', 6.7, color=muted, align='center')
    operational = card.validation
    confusion_table(fig, .735, operational, border)
    label(.735, .291, confusion_counts(operational), 7, align='center')
    if operational:
        confidence = pct(operational['confidence'])
        iou = f'{number(operational["match_iou"], fraction=True):.2f}'.replace('.', ',')
        precision, recall, f1 = (pct(operational[k]) for k in OPERATING)
        label(.735, .275, f'Conf. {confidence}   ·   Pareamento: IoU > {iou}', 7, align='center')
        label(.735, .260, f'Precisão {precision}   ·   Recall {recall}   ·   F1-score {f1}',
              7, align='center')
    else:
        label(.735, .275, 'Auditoria de validação indisponível', 7, color=muted, align='center')

    section(.240, 'G  Resultados dos testes')
    columns = (.05, .31, .44, .555, .66, .79, .94)
    headers = ('Conjunto de teste', 'Imagens', 'Precisão¹', 'Recall¹', 'F1-score¹', 'mAP50', 'mAP50–95')
    for x, title in zip(columns, headers):
        label(x, .221, title, 7.2, bold=True, align='left' if x == columns[0] else 'right')
    for i, (test, title) in enumerate(TEST_LABELS.items()):
        row = card.tests.get(test, {})
        y = .202 - i * .017
        images = row.get('images', card.counts.get(test, (None,))[0])
        label(columns[0], y, title if row else f'{title}†', 7.4)
        for x, value in zip(columns[1:], [shown(images), *(pct(row.get(k)) for k in TEST_METRICS)]):
            label(x, y, value, 7.4, align='right')
        rule(y - .008)
    label(.05, .135, '¹ Métricas calculadas com o limiar de confiança definido na validação. mAP da avaliação experimental final, com confiança inicial de 0,001.',
          6.6, color=muted)
    if any(not card.tests.get(test) for test in TESTS):
        label(.95, .120, '† Pendente', 7, color=muted, align='right')
    label(.05, .120, '* Avaliação complementar de mudança de aparência, com limitação de independência espacial.',
          7, color=muted)

    rule(.102)
    label(.05, .085, f'Boccia Vision  /  {VERSION}  /  {card.status}', 8, bold=True)
    label(.95, .085, date, 8, align='right')
    label(.05, .068, f'Ficha {card.name}  ·  Geração {generation_id}', 7, color=muted)
    label(.05, .053, 'Fontes: treinamento, manifesto, auditorias de validação e teste. Rastreabilidade em generation_config.json.',
          6.8, color=muted)
    return fig


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode', choices=(*MODES, 'all'), default='generic')
    cli.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument('--sources', nargs='+', choices=tuple(SOURCES), default=tuple(SOURCES))
    cli.add_argument('--augmentation', choices=(*AUGS, 'both'), default='both')
    for name, default in (
        ('runs-dir', 'runs/experiment_v01'),
        ('manifest', 'data/processed/experiment_v01_seed42/split_manifest.csv'),
        ('validation-audit-dir', 'runs/confidence_audit_v01'),
        ('independent-audit-dir', 'runs/confidence_audit_independent_v01_greedy'),
        ('test-summary', 'runs/evaluation_cpu_v01/summary_tests_cpu.csv'),
        ('matrix-transcriptions', 'experiments/v01/generic_original_confusion_matrices.csv'),
        ('output', 'runs/model_cards_v01'),
    ):
        cli.add_argument(f'--{name}', type=Path, default=ROOT / default)
    cli.add_argument('--dpi', type=int, default=300)
    cli.add_argument('--allow-partial', action='store_true', help='Inclui treinamentos concluídos com dados pendentes.')
    cli.add_argument('--dry-run', action='store_true', help='Verifica os dados e lista os arquivos previstos.')
    return cli


def output_paths(target, card):
    return (target / card.mode / extension / f'{card.name}.{extension}' for extension in ('pdf', 'png'))


def eligible(card, allow_partial):
    return not card.conflicts and (card.path / 'completed.json').is_file() and (allow_partial or not card.missing)


def out_csv(path, rows, columns):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def out_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=str)
        stream.write('\n')


def print_plan(target, cards, chosen):
    print(f'Geração prevista em {target}')
    for card in cards:
        print(f'{card.name} | {card.status}')
        for path in sorted(card.files):
            print(f'  Fonte: {path}')
        for description, items in (('Pendente', card.missing), ('Conflito', card.conflicts), ('Nota', card.notes)):
            for item in items:
                print(f'  {description}: {item}')
        if card in chosen:
            for path in output_paths(target, card):
                print(f'  Saída: {path}')
    for mode in MODES:
        if any(c.mode == mode for c in chosen):
            print(f'  Saída: {target / APPENDICES[mode]}')
    for filename in ('model_cards_summary.csv', 'original_confusion_matrices.csv', 'coverage.csv', 'errors.json', 'generation_config.json'):
        print(f'  Saída: {target / filename}')
    print(f'{len(chosen)} ficha(s) prevista(s) de {len(cards)} seleção(ões).')


def summary_row(card, target, date):
    pdf, png = output_paths(target, card)
    return dict(
        run=card.name, mode=card.mode, source=card.source, augmentation=card.augmentation, seed=card.seed,
        version=VERSION, generated=date, status=card.status, architecture=card.architecture,
        **{key: card.settings.get(key) for key in SETTINGS},
        epochs_completed=card.epochs, peak_epoch=card.peak.get('epoch'), total_seconds=card.total,
        seconds_per_epoch=card.total / card.epochs if card.total is not None and card.epochs else None,
        **{f'{split}_{name}': value for split in ('train', 'val') for name, value in
           zip(('images', 'instances'), card.counts.get(split, [None, None]))},
        **{f'peak_{field}': card.peak.get(key) for field, key in
           zip(('precision', 'recall', 'map50', 'map50_95'), TRAIN_METRICS)},
        validation_confidence=card.validation.get('optimal_conf'),
        delta_map_pp=map_gap(card.peak),
        f1_smoothed_peak=card.validation.get('f1_curve_peak'),
        f1_smoothed_peak_confidence=card.validation.get('peak_confidence'),
        **{f'{test}_{key}': card.tests.get(test, {}).get(key) for test in TESTS for key in TEST_METRICS},
        weights_sha256=card.weights_hash, manifest_sha256=card.manifest_hash,
        pdf=str(pdf.relative_to(target)), png=str(png.relative_to(target)),
    )


def appendix_front(mode, selected, date, *, guide=False):
    """Páginas iniciais A4, coerentes com a seleção efetivamente gerada."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    fig = Figure(figsize=(210 / 25.4, 297 / 25.4), facecolor='white')
    prefix = 'A' if mode == 'generic' else 'B'
    ink, muted, accent = '#0F172A', '#475569', '#2563EB'

    def label(y, value, size=11, bold=False, color=ink, x=.08):
        fig.text(x, y, value, ha='left', va='top', fontsize=size,
                 fontfamily='DejaVu Sans', weight='bold' if bold else 'normal', color=color)

    def paragraph(y, value, width=86, size=10):
        lines = wrap(value, width=width, break_long_words=False, break_on_hyphens=False)
        label(y, '\n'.join(lines), size=size)
        return y - len(lines) * .019 - .019

    fig.add_artist(Rectangle((.08, .95), .84, .004, color=accent, transform=fig.transFigure))
    if not guide:
        label(.925, 'BOCCIA VISION  /  EXPERIMENTO V01', 10, True, accent)
        label(.845, f'APÊNDICE {prefix}', 31, True)
        label(.765, 'Fichas individuais dos modelos\nexperimentais', 22, True)
        y = paragraph(.655, 'Boccia Vision: uma análise da contribuição de dados sintéticos para a detecção de bolas de bocha paralímpica.')
        label(y, 'Eduardo Alves Braz de Medeiros', 11, True)
        y = paragraph(y - .055, f'Este apêndice reúne {len(selected)} ficha(s) de {MODE_LABELS[mode].lower()} do experimento Boccia Vision 1.0. A numeração é fixa por composição, condição e semente.')
        complete = len(selected) == len(SOURCES) * len(AUGS) * len(SEEDS)
        if not complete or any(c.status != 'Completa' for c in selected):
            y = paragraph(y, 'Seleção parcial ou preliminar: as fichas ausentes ou incompletas não representam resultados adicionais.')
        for source in SOURCES:
            group = [c for c in selected if c.source == source]
            if group:
                ids = [card_number(c) for c in group]
                if len(group) == len(AUGS) * len(SEEDS):
                    id_text = f'{ids[0]}–{ids[-1]}'
                else:
                    id_text = f'{len(group)} ficha(s)'
                label(y, id_text, 12, True, SOURCES[source][1])
                label(y, f'{SOURCE_LABELS[source].capitalize()}', 11, x=.32)
                y -= .048
    else:
        label(.925, f'APÊNDICE {prefix}  /  GUIA DE INTERPRETAÇÃO', 10, True, accent)
        label(.865, 'Como interpretar as fichas', 24, True)
        sections = [
            ('A–B | Identificação e configuração', 'Cada ficha identifica uma execução individual: composição, aumento de dados e semente. Os parâmetros e contagens vêm dos registros experimentais.'),
            ('C | Indicadores de desempenho', 'Precisão, recall e mAP referem-se à melhor época (maior mAP50–95). O F1-score suavizado e o limiar individual vêm da auditoria de validação; o F1 por contagens pode diferir do pico suavizado. Δ mAP é mAP50 menos mAP50–95, em p.p.'),
            ('D–E | Curvas', 'Evolução das perdas e do mAP, além das curvas de precisão, recall, F1-score e precisão–recall. A linha tracejada indica a melhor época por mAP50–95. As imagens originais das curvas são preservadas.'),
            ('F | Matrizes de confusão', 'TP: verdadeiros positivos; FP: falsos positivos; FN: falsos negativos. A matriz original não é diretamente comparável à auditada, pois os parâmetros originais de confiança e IoU não foram verificados. A matriz auditada informa o limiar individual e o critério de pareamento.'),
            ('G | Resultados dos testes', 'Precisão, recall e F1-score (¹) são calculados com o limiar definido na validação, sem reajuste nos testes. mAP corresponde à avaliação experimental final na confiança inicial de 0,001. Teste de variação de aparência: independência espacial limitada.'),
            ('Rastreabilidade e leitura', 'O rodapé mantém o identificador computacional original. Os marcadores do PDF permitem localizar composição, condição e semente. Consulte generation_config.json para fontes, ordem e hashes.'),
        ]
        y = .795
        for title, body in sections:
            label(y, title, 11, True, accent)
            y = paragraph(y - .029, body, width=93, size=9.3)
    label(.055, f'Boccia Vision 1.0  /  Apêndice {prefix}  /  Versão editorial {LAYOUT_VERSION}  /  {date}', 8, color=muted)
    return fig


def assemble_appendix(target, mode, selected, date):
    """Reúne as fichas individuais, sem rasterizá-las, e cria os marcadores."""
    import fitz

    with fitz.open() as document:
        for guide in (False, True):
            page = appendix_front(mode, selected, date, guide=guide)
            with BytesIO() as buffer:
                page.savefig(buffer, format='pdf')
                with fitz.open(stream=buffer.getvalue(), filetype='pdf') as opening:
                    document.insert_pdf(opening)
            page.clear()
        toc = [[1, f'Identificação do Apêndice {"A" if mode == "generic" else "B"}', 1],
               [1, 'Guia de interpretação', 2]]
        last_source = last_aug = None
        for card in selected:
            page_number = len(document) + 1
            if card.source != last_source:
                toc.append([1, SOURCE_LABELS[card.source].capitalize(), page_number])
                last_source, last_aug = card.source, None
            if card.augmentation != last_aug:
                toc.append([2, AUG_LABELS[card.augmentation].capitalize(), page_number])
                last_aug = card.augmentation
            toc.append([3, f'{card_number(card)} — {card_title(card)}', page_number])
            pdf, _ = output_paths(target, card)
            with fitz.open(pdf) as individual:
                check(len(individual) == 1, f'Ficha com número inesperado de páginas: {card.name}')
                document.insert_pdf(individual)
        document.set_toc(toc)
        document.save(target / APPENDICES[mode], garbage=3, deflate=True)


def generate(target, args, cards, chosen, timestamp):
    import fitz  # Dependência do PDF, antes de criar arquivos.
    from matplotlib import rc_context

    target.mkdir(parents=True, exist_ok=False)
    date = timestamp.date().isoformat()
    errors = [{'run': c.name, 'error': issue} for c in cards for issue in c.conflicts]
    rendered = []
    loss_values = defaultdict(list)
    if len(chosen) > 1:
        for card in chosen:
            for row in card.history:
                for key, value in row.items():
                    if key.endswith('_loss') and value is not None:
                        loss_values[key.split('/')[1].removesuffix('_loss')].append(value)
    loss_limits = {}
    for key, values in loss_values.items():
        lower, upper = min(values), max(values)
        margin = .05 * (upper - lower) or .05 * max(upper, 1)
        loss_limits[key] = (lower - margin, upper + margin)
    with rc_context({'pdf.fonttype': 42, 'savefig.bbox': None, 'font.family': 'DejaVu Sans'}):
        for mode in MODES:
            for extension in ('pdf', 'png'):
                (target / mode / extension).mkdir(parents=True)
            selected = [card for card in chosen if card.mode == mode]
            if not selected:
                continue
            for card in selected:
                pdf, png = output_paths(target, card)
                page = None
                try:
                    page = draw_card(card, target.name, date, loss_limits)
                    page.savefig(pdf, dpi=args.dpi)
                    page.savefig(png, dpi=args.dpi)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append({'run': card.name, 'error': str(exc)})
                    pdf.unlink(missing_ok=True)
                    png.unlink(missing_ok=True)
                else:
                    rendered.append(card)
                    print(f'Gerada: {pdf}')
                finally:
                    if page is not None:
                        page.clear()
            successful = [c for c in rendered if c.mode == mode]
            if successful:
                assemble_appendix(target, mode, successful, date)
    summaries = [summary_row(card, target, date) for card in rendered]
    columns = list(summaries[0]) if summaries else list(summary_row(cards[0], target, date))
    out_csv(target / 'model_cards_summary.csv', summaries, columns)
    matrices = [card.original_matrix for card in rendered if card.original_matrix]
    out_csv(target / 'original_confusion_matrices.csv', matrices,
            ['run', 'image_path', 'image_sha256', 'tp', 'fp', 'fn', 'status', 'orientation', 'verification',
             'source', 'source_sha256'])
    coverage = [
        dict(run=c.name, mode=c.mode, source=c.source, augmentation=c.augmentation, seed=c.seed,
             status=c.status, generated=c in rendered, validation=bool(c.validation),
             original_matrix_verified=bool(c.original_matrix),
             **{test: test in c.tests for test in TESTS},
             missing=' | '.join(c.missing), conflicts=' | '.join(c.conflicts), notes=' | '.join(c.notes))
        for c in cards
    ]
    out_csv(target / 'coverage.csv', coverage, list(coverage[0]))
    out_json(target / 'errors.json', errors)
    source_files = {path for card in cards for path in card.files if path.is_file()}
    out_json(target / 'generation_config.json', dict(
        version=VERSION, layout_version=LAYOUT_VERSION, generation_id=target.name, generated=timestamp.isoformat(),
        appendix_cards={c.name: card_number(c) for c in rendered},
        matching_algorithm=MATCHING, cli=vars(args), order=[c.name for c in rendered],
        loss_axis_limits=loss_limits,
        training_reference='Primeira época com o maior mAP50–95 em results.csv',
        test_metrics='Precisão, recall e F1-score com limiar de validação (validation_optimal); mAP da avaliação experimental final; CPU só para verificação.',
        source_sha256={str(path): sha(path) for path in sorted(source_files)},
        sources_by_run={card.name: sorted(map(str, card.files)) for card in cards},
    ))
    return int(bool(errors) or len(rendered) != len(cards))


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.dpi < 1:
        cli.error('--dpi deve ser positivo')
    for field_name in ('runs_dir', 'manifest', 'validation_audit_dir', 'independent_audit_dir', 'test_summary',
                       'matrix_transcriptions', 'output'):
        setattr(args, field_name, getattr(args, field_name).resolve())
    sha.cache_clear()
    cards = scan_cards(args)
    chosen = [card for card in cards if eligible(card, args.allow_partial)]
    timestamp = datetime.now().astimezone()
    target = args.output / timestamp.strftime('%Y%m%d_%H%M%S_%f')
    print_plan(target, cards, chosen)
    if args.dry_run:
        return int(len(chosen) != len(cards))
    return generate(target, args, cards, chosen, timestamp)


if __name__ == '__main__':
    raise SystemExit(main())
