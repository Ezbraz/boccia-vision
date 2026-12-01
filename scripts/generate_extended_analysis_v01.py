#!/usr/bin/env python3
"""Boccia Vision v01 — Representações 04 a 07, sem executar inferências."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import product
from pathlib import Path, PureWindowsPath
import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
from PIL import Image
import yaml

if __package__:
    from . import generate_analysis_v01 as base
    from . import generate_dataset_analysis_v01 as datasets
    from . import evaluate_experiment_cpu as evaluator
    from . import audit_validation_cpu_comparison_v01 as gap_audit
    from .train_experiment_v01 import OFF as AUGMENTATION_FIELDS
else:
    import generate_analysis_v01 as base
    import generate_dataset_analysis_v01 as datasets
    import evaluate_experiment_cpu as evaluator
    import audit_validation_cpu_comparison_v01 as gap_audit
    from train_experiment_v01 import OFF as AUGMENTATION_FIELDS

plt = base.plt
inputs = base.inputs
REPS = {'04': '04_augmentation', '05': '05_generalization',
        '06': '06_localization', '07': '07_qualitative'}
META = ['run', 'mode', 'source', 'augmentation', 'seed', 'evaluation']
METRICS = base.PERFORMANCE | base.EFFICIENCY
COUNTS = ['tp', 'fp', 'fn']
SCORES = ['precision_op', 'recall_op', 'f1_op']
PROTOCOL = ('imgsz', 'match_iou', 'nms_iou', 'max_det', 'ultralytics')
COLORS = {'TP': '#16A34A', 'FP': '#D97706', 'FN': '#DC2626', 'GT': '#64748B'}
CRITERIA = ('random', 'high_density', 'low_density', 'small', 'tp', 'fp', 'fn', 'high_error', 'low_error',
            'success', 'difference', 'appearance', 'overlap')
ERRORS = (*inputs.DATA_ERRORS, RuntimeError)


def check(condition, message):
    inputs.check(condition, message)


class ReviewFigures(base.Figures):
    def save(self, fig, *args, **kwargs):
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(base.PortugueseScalarFormatter())
        super().save(fig, *args, **kwargs)


def label(mode, source, aug, seed, evaluation, run):
    return dict(zip(META, (run, mode, source, aug, seed, evaluation)))


def identity(card, scope):
    return label(card.mode, card.source, card.augmentation, card.seed, scope, card.name)


def divide(n, d):
    return n/d if d else None


def operational(tp, fp, fn):
    return dict(precision_op=divide(tp, tp+fp), recall_op=divide(tp, tp+fn), f1_op=divide(2*tp, 2*tp+fp+fn))


def training_pair(off, on):
    left, right = (card.load(card.path/'job.json', inputs.read_json) for card in (off, on))
    for name in ('mode', 'source', 'seed', 'manifest_sha256', 'initial_weights_sha256', 'ultralytics', 'torch',
                 'albumentations_custom'):
        if left.get(name) != right.get(name):
            return f'Configuração de treino divergente: {name}'
    if not left.get('initial_weights_sha256'):
        return 'Proveniência dos pesos iniciais indisponível'
    ignored = set(AUGMENTATION_FIELDS) | {'name', 'project', 'save_dir'}
    for card in (off, on):
        if not card.architecture or not card.epochs:
            return 'Treinamento incompleto'
    for key in (set(left['train_args']) | set(right['train_args'])) - ignored:
        if left['train_args'].get(key) != right['train_args'].get(key):
            return f'Parâmetro divergente: {key}'
    actual = [card.load(card.path/'args.yaml', lambda path: yaml.safe_load(path.read_text(encoding='utf-8-sig')))
              for card in (off,on)]
    for key in sorted((set(actual[0]) | set(actual[1])) - ignored):
        if actual[0].get(key) != actual[1].get(key):
            return f'Parâmetro efetivo divergente: {key}'
    return ''


def protocol_difference(a, b, fields):
    for key in fields:
        if not a.get(key) or not b.get(key) or str(a[key]) != str(b[key]):
            return f'{key} incompatível ou ausente'
    return ''


def paired(frame, cards, tolerance):
    by_name = {card.name: card for card in cards}
    reasons, rows = {}, []
    keys = ['mode', 'source', 'seed', 'evaluation', 'metric']
    for key, group in frame.groupby(keys, sort=False):
        attrs = dict(zip(keys, key))
        data = {r.augmentation: r for r in group.itertuples()}
        a, b = (data.get(aug) for aug in ('off', 'on'))
        off, on = (getattr(r, 'value', np.nan) for r in (a, b))
        reason = 'Par incompleto' if a is None or b is None or pd.isna(off) or pd.isna(on) else ''
        if not reason:
            cards_pair = by_name[a.run], by_name[b.run]
            if (a.run, b.run) not in reasons:
                reasons[a.run, b.run] = training_pair(*cards_pair)
            reason = reasons[a.run, b.run]
            scope = attrs['evaluation']
            if not reason and (scope in inputs.TESTS or attrs['metric'] in SCORES):
                first, second = (card.validation if scope == 'validation' else card.tests.get(scope, {})
                                 for card in cards_pair)
                scope_field = 'validation_fingerprint' if scope == 'validation' else 'test_sha256'
                reason = protocol_difference(first, second, (*PROTOCOL, 'device', scope_field))
        delta = None if reason else on-off
        outcome = None if delta is None else 'ganho' if delta > tolerance else 'perda' if delta < -tolerance else 'empate'
        rows.append(dict(**attrs, off=off, on=on, delta=delta, outcome=outcome, reason=reason,
                         unit='pp' if attrs['metric'] not in base.EFFICIENCY else
                         {'training_time': 'min', 'epoch_time': 's', 'epochs': 'épocas', 'peak_epoch': 'épocas'}[attrs['metric']]))
    return pd.DataFrame(rows)


def summarize_pairs(pairs):
    keys = ['mode', 'source', 'evaluation', 'metric', 'unit']
    output = []
    for key, cohort in pairs.groupby(keys, sort=False):
        delta = cohort.delta.dropna()
        stats = base.statistics(delta)
        outcome = cohort.outcome.value_counts()
        sd = stats['sd']
        output.append(dict(zip(keys, key)) | dict(**stats, n=len(delta), expected=len(cohort),
                      seeds=';'.join(str(seed) for seed in cohort.loc[cohort.delta.notna(), 'seed']),
                      mean_absolute_delta=delta.abs().mean(), paired_dz=stats['mean']/sd if sd else None,
                      **{k: int(outcome.get(k, 0)) for k in ('ganho', 'empate', 'perda')}))
    return pd.DataFrame(output)


def gap(card, test, metric, *, validation=None):
    v, t = card.validation if validation is None else validation, card.tests.get(test, {})
    if validation == {}:
        return None, 'Validação CPU complementar indisponível'
    reason = protocol_difference(v, t, (*PROTOCOL, 'device', 'weights_sha256', 'validation_fingerprint'))
    if not reason:
        field = base.BASELINE[metric] if metric in base.BASELINE else base.OPERATING[metric]
        if v.get(field) in (None, '') or t.get(field) in (None, ''):
            reason = 'Métrica indisponível'
        else:
            if metric in SCORES and not np.isclose(float(v['optimal_conf']), float(t['validation_optimal_conf']), rtol=0, atol=1e-10):
                reason = 'Confiança operacional divergente'
            else:
                return 100*(float(t[field])-float(v[field])), ''
    return None, reason


def load_gap_validation(args,cards):
    path=getattr(args,'gap_validation_csv',None)
    if '05' not in args.representations or path is None:
        return None,{}
    root=path.parent
    cfg_path=root/'audit_config.json'
    cfg=inputs.read_json(cfg_path)
    test_cfg=args.independent_audit_dir/'audit_config.json'
    check(cfg['purpose']==gap_audit.PURPOSE and cfg['protocol_sha256']==gap_audit.PROTOCOL_SHA
          and cfg['protocol']==gap_audit.PROTOCOL,'Protocolo complementar incompatível.')
    check(cfg['manifest_sha256']==inputs.sha(args.manifest) and
          cfg['independent_config_sha256']==inputs.sha(test_cfg),'Configuração de referência dos gaps diverge.')
    source_hashes={str(p):inputs.sha(p) for p in (path,cfg_path)}
    csv_rows=inputs.indexed_csv(path,('run',))
    for row in csv_rows.values():
        check(set(row)==set(gap_audit.RESULT_FIELDS),'Schema do CSV complementar incompatível.')
    results={}
    for card in cards:
        if card.mode!='generic' or (card.name,) not in csv_rows:
            continue
        check(bool(card.validation),'Limiar original ausente.')
        row=csv_rows[(card.name,)]
        card.identity(row)
        card.evaluation_identity(row)
        model=root/card.name
        marker_path,result_path=model/'completed.json',model/'result.json'
        marker=inputs.read_json(marker_path)
        result=inputs.read_json(result_path)
        check(inputs.sha(result_path)==row['result_sha256']==marker['files_sha256']['result.json'],
              f'Hash do resultado complementar diverge: {card.name}')
        for key in gap_audit.RESULT_FIELDS:
            if key!='result_sha256':
                check(row[key]==('' if result[key] is None else str(result[key])),
                      f'CSV complementar diverge do resultado publicado: {card.name}/{key}')
        expected=dict(run=card.name,source=card.source,augmentation=card.augmentation,seed=card.seed,
            split='val',images=125,gt_instances=1006,optimal_conf=float(card.validation['optimal_conf']),
            torch=cfg['dependencies']['torch'],weights_sha256=card.weights_hash,manifest_sha256=card.manifest_hash,
            validation_fingerprint=card.validation['validation_fingerprint'],purpose=gap_audit.PURPOSE,
            origin='executado_cpu',protocol_sha256=gap_audit.PROTOCOL_SHA,nms_iou=gap_audit.PROTOCOL['iou'],
            **{k:gap_audit.PROTOCOL[k] for k in ('device','imgsz','match_iou','max_det','ultralytics','matching_algorithm')})
        gap_audit.verify_result(result,expected)
        inputs.fingerprint(result['validation_files_sha256'])
        check(marker['test_audit_config_sha256']==cfg['independent_config_sha256']
              and marker['dependencies']==cfg['dependencies'],'Dependências ou configuração do teste divergentes.')
        for test, test_row in card.tests.items():
            test_marker=args.independent_audit_dir/card.name/test/'completed.json'
            test_summary=test_marker.parent/'summary_confidence.csv'
            check(test_marker.is_file() and marker['test_reference_sha256'].get(test)==inputs.sha(test_marker),
                  f'Marcador de referência do teste diverge: {card.name}/{test}')
            check(test_summary.is_file() and marker['test_summary_sha256'].get(test)==inputs.sha(test_summary),
                  f'Resumo de referência do teste diverge: {card.name}/{test}')
            p=inputs.read_json(test_marker)['provenance']
            check(p['threads']==gap_audit.PROTOCOL['threads'] and p['torch']==result['torch']
                  and p['protocol']=='independent_generic_v1' and
                  p['matching_algorithm']==test_row['matching_algorithm']==result['matching_algorithm'],
                  f'Runtime ou pareamento incompatível: {card.name}/{test}')
        results[card.name]=result
        source_hashes.update({str(p):inputs.sha(p) for p in (marker_path,result_path)})
    return results,source_hashes


def gap_device_evidence(cards, args):
    """Compara os dispositivos registrados em três artefatos, sem inferir equivalência."""
    rows = []
    test_config = args.independent_audit_dir/'audit_config.json'
    test_device = inputs.read_json(test_config).get('device') if test_config.is_file() else None
    for card in cards:
        if not card.validation:
            continue
        val_device = card.validation.get('device')
        metadata = sorted(p for p in card.files if p.name=='metadata.json' and p.parent.name==card.name)
        val_sources = []
        for path in metadata:
            audit = inputs.read_json(path)
            check(str(audit['device'])==str(val_device),f'Dispositivo da validação diverge em {path}')
            cfg = path.parent.parent/'audit_config.json'
            if cfg.is_file():
                check(str(inputs.read_json(cfg)['device'])==str(val_device),f'Dispositivo diverge em {cfg}')
                val_sources.append(str(cfg))
            val_sources.append(str(path))
        for scope in args.datasets:
            if not (row := card.tests.get(scope)):
                continue
            marker = args.independent_audit_dir/card.name/scope/'completed.json'
            prior = inputs.read_json(marker)['provenance']
            independent = row.get('device')
            if test_device is not None:
                check(str(test_device)==str(independent),f'Dispositivo do teste diverge em {marker}')
            if prior.get('validation_device') is not None:
                check(str(prior['validation_device'])==str(val_device),f'Dispositivo da validação diverge em {marker}')
            evidence = ('ausente' if not val_device or not independent else 'diferença registrada'
                        if str(val_device)!=str(independent) else 'mesmo dispositivo registrado')
            rows.append(dict(**identity(card,scope),validation_device=val_device,test_device=independent,
                             device_evidence=evidence,validation_artifacts=';'.join(val_sources),
                             test_config=str(test_config) if test_config.is_file() else '',test_marker=str(marker),
                             weights_sha256=row['weights_sha256'],validation_fingerprint=row['validation_fingerprint'],
                             matching_algorithm=row.get('matching_algorithm')))
    return pd.DataFrame(rows)


def read_audit(card, path, filename, threshold='validation_optimal'):
    source = path/filename
    frame = card.load(source, pd.read_csv)
    check({'run', 'source', 'augmentation', 'seed', 'test', 'threshold_type', 'confidence'} <= set(frame),
          f'Schema incompatível: {source}')
    for key, val in identity(card, path.name).items():
        if key not in ('mode', 'evaluation'):
            check(frame[key].eq(val).all(), f'{key} diverge em {source}')
    check(frame.test.eq(path.name).all(), f'Teste diverge em {source}')
    if threshold:
        frame = frame[frame.threshold_type == threshold].copy()
        check(np.allclose(frame.confidence, float(card.tests[path.name]['confidence']), rtol=0, atol=1e-10),
              f'Limiar operacional diverge em {source}')
    return frame


def verify_image_rows(frame, summary, manifest):
    check(not frame.image.duplicated().any() and set(frame.image) == set(manifest), 'Imagens auditadas divergem do manifesto')
    for row in frame.itertuples():
        values = [row.tp, row.fp, row.fn]
        check(all(float(v).is_integer() and v >= 0 for v in values), 'Contagem negativa ou não inteira')
        check(row.tp+row.fn == row.gt_instances == int(manifest[row.image]['annotations'])
              and row.tp+row.fp == row.predictions, f'Contagens incoerentes em {row.image}')
    for key in COUNTS:
        check(frame[key].sum() == int(summary[key]), f'Total {key} diverge de summary_confidence')


def density_band(n):
    return datasets.DENSITY_NAMES[int(np.searchsorted(datasets.DENSITY_EDGES[1:], n, side='right'))]


def size_band(n):
    return datasets.SIZE_NAMES[int(np.searchsorted(datasets.SIZE_EDGES[1:], n, side='right'))]


def detection_rates(rows):
    tp, fp, fn = (int(rows[key].sum()) for key in COUNTS)
    return dict(tp=tp, fp=fp, fn=fn, images=len(rows), instances=tp+fn, **operational(tp, fp, fn),
                fp_per_image=divide(fp, len(rows)), fn_per_image=divide(fn, len(rows)),
                missed_gt=divide(fn, tp+fn), incorrect_predictions=divide(fp, tp+fp))


def density_rows(per_image, meta):
    bands = per_image.gt_instances.map(density_band)
    for band in datasets.DENSITY_NAMES:
        yield dict(**meta, density=band, **detection_rates(per_image[bands == band]))


def confidence_rows(card, path, per_image):
    df = read_audit(card, path, 'summary_confidence.csv', None)
    records = []
    seen = set()
    for row in df.to_dict('records'):
        key = (row['threshold_type'], row['confidence'])
        check(key not in seen, f'Limiar duplicado em {path}')
        seen.add(key)
        reference = card.tests[path.name]
        for field in ('weights_sha256', 'manifest_sha256', 'test_sha256', 'matching_algorithm', 'validation_fingerprint',
                      'validation_optimal_conf', 'device', *PROTOCOL):
            if field in ('validation_optimal_conf', 'imgsz', 'match_iou', 'nms_iou', 'max_det'):
                inputs.same(row[field], float(reference[field]), field)
            else:
                inputs.same(row[field], reference[field], field)
        counts = [inputs.count(row[k]) for k in COUNTS]
        scores = operational(*counts)
        for short, field in zip(SCORES, inputs.OPERATING):
            actual, expected = row[field], scores[short]
            check(pd.isna(actual) if expected is None else np.isclose(actual, expected, atol=1e-10),
                  f'{field} diverge em {path}')
        check(int(row['images']) == len(per_image) and counts[0]+counts[2] == int(row['gt_instances'])
              == int(per_image.gt_instances.sum()), f'Contagem de imagens/GT diverge em {path}')
        records.append(dict(**identity(card, path.name), threshold_type=row['threshold_type'], confidence=row['confidence'],
                            **dict(zip(COUNTS, counts)), **scores))
    check(sum(r['threshold_type'] == 'validation_optimal' for r in records) == 1, 'Esperado um limiar operacional')
    return records


def gt_records(file_list, manifest):
    result = []
    for image, path, _, _ in file_list:
        row = manifest[image.name]
        width, height = int(row['actual_width']), int(row['actual_height'])
        wr, hr, _, _ = datasets.resize_geometry(width, height, 960, 'long-side')
        raw = path.read_text(encoding='utf-8-sig').splitlines()
        for i, (line, cells) in enumerate((n, line.split()) for n, line in enumerate(raw, 1) if line.strip()):
            cls, x, y, w, h = map(float, cells)
            result.append(dict(image=image.name, gt_index=i, annotation_line=line, class_id=int(cls), x=x, y=y, w=w, h=h,
                               image_w=width, image_h=height, size960=np.sqrt(w*wr*h*hr)))
    columns = ['image', 'gt_index', 'annotation_line', 'class_id', 'x', 'y', 'w', 'h', 'image_w', 'image_h', 'size960']
    return pd.DataFrame(result, columns=columns)


def join_matches(matches, gt, per_image, tolerance=.04):
    id_gt, id_pred = ['image', 'gt_index'], ['image', 'pred_index']
    check(not matches.duplicated(id_gt).any() and not matches.duplicated(id_pred).any(), 'Pareamento duplicado')
    check(all((values >= 0).all() and (values % 1 == 0).all()
              for values in (matches.gt_index, matches.pred_index)), 'Índice de pareamento inválido')
    check(set(matches.image) <= set(per_image.image), 'Pareamento aponta para imagem ausente')
    joined = matches.merge(gt, on=id_gt, how='left', validate='one_to_one')
    check(joined.annotation_line.notna().all(), 'gt_index não corresponde ao YOLO')
    check(matches.groupby('image').size().reindex(per_image.image, fill_value=0).tolist() == per_image.tp.tolist(),
          'Pareamentos não cobrem os TPs por imagem')
    for coord, dim in [('x', 'image_w'), ('y', 'image_h')]:
        check(np.allclose(joined[coord]*joined[dim], joined[f'gt_center_{coord}'], rtol=0, atol=tolerance),
              f'Centro GT em {coord} não confere com gt_index')
    check((joined.iou.gt(.5) & joined.iou.le(1)).all() and (joined.pred_conf.gt(joined.confidence) & joined.pred_conf.le(1)).all(),
          'IoU ou confiança incompatível com pareamento')
    check(np.allclose(joined.gt_size_input_px, joined.size960, rtol=0, atol=tolerance), 'Dimensão de entrada diverge')
    joined['dx'] = joined.pred_center_x - joined.gt_center_x
    joined['dy'] = joined.pred_center_y - joined.gt_center_y
    joined['center_px'] = np.hypot(joined.dx, joined.dy)
    joined['center_diagonal'] = joined.center_px / np.hypot(joined.image_w, joined.image_h)
    original = np.sqrt(joined.w*joined.image_w*joined.h*joined.image_h)
    joined['center_bbox'] = joined.center_px / original
    check(np.allclose(joined.center_px, joined.center_error_px, rtol=0, atol=1e-4), 'Erro deduzido não coincide com auditoria')
    check(np.allclose(original, joined.gt_size_original_px, rtol=0, atol=tolerance), 'Dimensão original diverge')
    check(np.allclose(joined.center_bbox, joined.center_error_norm, rtol=.005, atol=1e-5), 'Normalização da auditoria diverge')
    return joined


def spatial_counts(objects, grid, minimum):
    frame = objects.copy()
    frame['row'] = np.minimum((frame.y.astype(float)*grid).astype(int), grid-1)
    frame['col'] = np.minimum((frame.x.astype(float)*grid).astype(int), grid-1)
    index = pd.MultiIndex.from_product((range(grid), range(grid)), names=['row', 'col'])
    summary = frame.groupby(['row', 'col']).agg(gt=('detected', 'size'), tp=('detected', 'sum')).reindex(index, fill_value=0)
    summary['fn'] = summary['gt']-summary.tp
    summary['support'] = summary['gt'].ge(minimum)
    summary['recall'] = summary.tp / summary['gt'].where(summary.support)
    summary['fn_rate'] = summary.fn / summary['gt'].where(summary.support)
    return summary.reset_index()


def size_rows(objects, pairs, meta):
    for band in datasets.SIZE_NAMES:
        objects_in_band = objects[objects.size960.map(size_band) == band]
        detected = pairs[pairs.size960.map(size_band) == band]
        n = len(objects_in_band)
        tp = int(objects_in_band.detected.sum())
        yield dict(**meta, size=band, gt=n, tp=tp, fn=n-tp, recall=divide(tp, n),
                   iou_mean=detected.iou.mean(), center_px_mean=detected.center_px.mean(),
                   center_bbox_mean=detected.center_bbox.mean())


def prediction_records(card, root, test, audited, matched, reference):
    path = root/card.name/test
    completion = card.load(path/'completed.json', inputs.read_json)
    ref = card.tests[test]
    provenance = completion['provenance']
    for key in ('weights_sha256', 'manifest_sha256', 'test_sha256', 'validation_fingerprint', 'matching_algorithm'):
        inputs.same(provenance[key], ref[key], key)
    check(provenance['run'] == card.name and provenance['test'] == test, 'Identidade da exportação incompatível')
    inputs.same(provenance['validation_optimal_conf'], float(ref['confidence']), 'Limiar recuperado')
    source = path/'predictions.csv'
    check(inputs.sha(source) == completion['predictions_sha256'], 'SHA-256 das previsões recuperadas diverge')
    recorded = completion['prediction_reference_sha256']
    for name in ('completed.json', 'per_image.csv', 'matched_detections.csv'):
        check(inputs.sha(reference/name) == recorded[name], f'Referência de recuperação diverge: {name}')
    predictions = card.load(source, pd.read_csv)
    fields = ['x1', 'y1', 'x2', 'y2']
    check(not predictions.duplicated(['image', 'pred_index']).any() and set(predictions.image) <= set(audited.image),
          'Identificadores recuperados inválidos')
    check(predictions.status.isin(('TP', 'FP')).all() and predictions['class_id'].eq(0).all(), 'Classe/estado inválido')
    check(np.isfinite(predictions[fields].to_numpy(dtype=float)).all() and
          ((predictions.x2 >= predictions.x1) & (predictions.y2 >= predictions.y1)).all(), 'Caixa recuperada inválida')
    check(predictions.pred_conf.gt(float(ref['confidence'])).all(), 'Previsão abaixo da confiança operacional')
    for status, key in [('TP', 'tp'), ('FP', 'fp')]:
        values = predictions[predictions.status == status].groupby('image').size()
        check(values.reindex(audited.image, fill_value=0).tolist() == audited[key].tolist(),
              f'Contagens recuperadas de {status} divergem')
    tp = predictions[predictions.status == 'TP'].merge(matched, on=['image', 'gt_index', 'pred_index'],
                                                       validate='one_to_one', suffixes=('', '_audit'))
    check(len(tp) == len(matched), 'Pares recuperados divergem')
    for field in ('pred_conf', 'iou'):
        check(np.allclose(tp[field], tp[f'{field}_audit'], rtol=0, atol=1e-6), f'{field} recuperado diverge')
    for axis, a, b in [('x', 'x1', 'x2'), ('y', 'y1', 'y2')]:
        check(np.allclose((tp[a]+tp[b])/2, tp[f'pred_center_{axis}'], rtol=0, atol=.001),
              'Centro recuperado diverge')
    return predictions


def add_dimensions(pairs, predictions):
    columns = ['width_error_px', 'height_error_px', 'width_error_relative', 'height_error_relative',
               'area_ratio', 'area_error_relative']
    if predictions.empty:
        return pairs.assign(**{col: np.nan for col in columns})
    chosen = predictions[predictions.status == 'TP'][['image', 'pred_index', 'x1', 'y1', 'x2', 'y2']]
    result = pairs.merge(chosen, on=['image', 'pred_index'], validate='one_to_one')
    gt_width, gt_height = result.w*result.image_w, result.h*result.image_h
    pw, ph = result.x2-result.x1, result.y2-result.y1
    result['width_error_px'], result['height_error_px'] = (pw-gt_width).abs(), (ph-gt_height).abs()
    result['width_error_relative'], result['height_error_relative'] = result.width_error_px/gt_width, result.height_error_px/gt_height
    result['area_ratio'] = (pw*ph)/(gt_width*gt_height)
    result['area_error_relative'] = (result.area_ratio-1).abs()
    return result


def localization_rows(pairs, metadata):
    fields = ('iou', 'dx', 'dy', 'center_px', 'center_diagonal', 'center_bbox', 'width_error_px', 'height_error_px',
              'width_error_relative', 'height_error_relative', 'area_ratio', 'area_error_relative')
    for scope, frame in [('instância', pairs), ('imagem', pairs.groupby('image')[list(fields)].mean())]:
        for metric in fields:
            values = frame[metric].dropna().to_numpy(dtype=float)
            stats = datasets.describe(values)
            yield dict(**metadata, metric=metric, weighting=scope, **stats,
                       p90=np.quantile(values, .90) if len(values) else None,
                       rmse=np.sqrt(np.mean(values**2)) if len(values) and metric != 'iou' else None)


def audited_images(card, path, manifest):
    summary = card.tests[path.name]
    rows = read_audit(card, path, 'per_image.csv')
    verify_image_rows(rows, summary, manifest)
    return rows


def native_details(card, path, manifest, gt, rows, args):
    summary = card.tests[path.name]
    matrix = card.load(path/'conf_validation_optimal/matrix.csv', pd.read_csv).set_index('predicted_true')
    check([matrix.loc['ball', 'ball'], matrix.loc['ball', 'background'], matrix.loc['background', 'ball']]
          == [int(summary[k]) for k in COUNTS], 'Matriz operacional diverge')
    matched = read_audit(card, path, 'matched_detections.csv')
    pairs = join_matches(matched, gt, rows)
    loc = read_audit(card, path, 'summary_localization.csv')
    check(len(loc) == 1 and loc.matched_count.iloc[0] == len(pairs), 'Resumo de localização diverge')
    for key, value in [('iou_mean', pairs.iou.mean()), ('center_error_px_mean', pairs.center_px.mean())]:
        check(np.isclose(loc[key].iloc[0], value, equal_nan=True, atol=1e-5), f'{key} diverge')
    sizes = read_audit(card, path, 'summary_by_size.csv')
    check(not sizes.size_bin.duplicated().any() and sizes.tp.sum() == len(pairs)
          and sizes.gt_instances.sum() == len(gt) and (sizes.tp+sizes.fn).equals(sizes.gt_instances),
          'Resumo legado de faixas diverge das contagens operacionais')
    hits = set(zip(pairs.image, pairs.gt_index))
    objects = gt.copy()
    objects['detected'] = [(i, gt_index) in hits for i, gt_index in zip(objects.image, objects.gt_index)]
    predictions = pd.DataFrame()
    recovered = args.prediction_audit_dir or args.independent_audit_dir
    if (recovered/card.name/path.name/'predictions.csv').is_file():
        predictions = prediction_records(card, recovered, path.name, rows, pairs, path)
        bounds = predictions.merge(pd.DataFrame([dict(image=i, width=int(row['actual_width']),
                    height=int(row['actual_height'])) for i, row in manifest.items()]), on='image', validate='many_to_one')
        check((bounds.x1.ge(0) & bounds.y1.ge(0) & bounds.x2.le(bounds.width) & bounds.y2.le(bounds.height)).all(),
              'Caixa recuperada fora do quadro')
    return rows, add_dimensions(pairs, predictions), objects, predictions


def validation_details(card, args, manifest):
    paths = sorted(p/card.name/'per_image.csv' for p in args.validation_audit_dir.iterdir()
                   if p.is_dir() and (p/card.name/'per_image.csv').is_file())
    if not paths or not card.validation:
        return None
    sets, sweeps = [], []
    optimal = float(card.validation['optimal_conf'])
    for path in paths:
        data = card.load(path, pd.read_csv)
        check(data.run.eq(card.name).all(), 'Identidade de validação por imagem diverge')
        filtered = data[data.threshold_type.isin(inputs.VAL_KINDS) & np.isclose(data.confidence, optimal, rtol=0, atol=1e-10)].copy()
        filtered['image'] = filtered.image.map(lambda name: PureWindowsPath(name).name)
        filtered['gt_instances'], filtered['predictions'] = filtered.tp+filtered.fn, filtered.tp+filtered.fp
        verify_image_rows(filtered, card.validation, manifest)
        sets.append(filtered)
        sweep = []
        for (kind, confidence), group in data.groupby(['threshold_type','confidence'],sort=False):
            group = group.copy()
            group['image'] = group.image.map(lambda name: PureWindowsPath(name).name)
            group['gt_instances'], group['predictions'] = group.tp+group.fn, group.tp+group.fp
            check(not group.image.duplicated().any() and set(group.image) == set(manifest),
                  'Cobertura divergente no sweep de validação')
            verify_image_rows(group, {key: int(group[key].sum()) for key in COUNTS}, manifest)
            tp, fp, fn = (int(group[key].sum()) for key in COUNTS)
            sweep.append(dict(**identity(card,'validation'),confidence=confidence,
                              threshold_type='validation_optimal' if kind in inputs.VAL_KINDS else 'fixed',
                              tp=tp,fp=fp,fn=fn,**operational(tp,fp,fn)))
            if kind=='fixed+optimal':
                sweep.append(sweep[-1] | {'threshold_type':'fixed'})
        sweeps.append(sweep)
    columns = ['image', *COUNTS]
    check(all(sets[0][columns].sort_values('image').reset_index(drop=True).equals(
        frame[columns].sort_values('image').reset_index(drop=True)) for frame in sets[1:]),
        'Conflito entre auditorias de validação por imagem')
    check(all(sorted(frame,key=lambda r:(r['threshold_type'],r['confidence'])) ==
              sorted(sweeps[0],key=lambda r:(r['threshold_type'],r['confidence'])) for frame in sweeps[1:]),
          'Curvas de confiança de validação conflitantes')
    return sets[0], sweeps[0]


def verified_previous(args, frame, manifest_hash, manifest):
    files = {}
    if args.analysis_dir:
        cfg = args.analysis_dir/'data_provenance.json'
        config = inputs.read_json(cfg)
        files[str(cfg)] = inputs.sha(cfg)
        for mode in frame['mode'].unique():
            path = args.analysis_dir/mode/'tables/normalized_results.csv'
            if not path.is_file():
                continue
            recorded = pd.read_csv(path)
            overlap = frame.merge(recorded, on=['run', 'evaluation', 'metric'], suffixes=('', '_previous'))
            overlap = overlap[overlap.value.notna() & overlap.value_previous.notna()]
            if len(overlap):
                check(all(config['runs'][name]['manifest_sha256'] == manifest_hash for name in overlap.run.unique()),
                      'Manifesto da Representação 02 incompatível')
                check(overlap.protocol.eq(overlap.protocol_previous).all() and
                      np.allclose(overlap.value, overlap.value_previous, atol=.0051, rtol=0), 'Representação 02 diverge')
            files[str(path)] = inputs.sha(path)
    if args.dataset_analysis_dir:
        prov = args.dataset_analysis_dir/'data_provenance.json'
        check(manifest_hash in inputs.read_json(prov)['files'].values(), 'Manifesto da Representação 03 incompatível')
        path = args.dataset_analysis_dir/'tables/image_statistics.csv'
        table = pd.read_csv(path)
        expected = {(role, name): int(row['annotations']) for role, records in manifest.items() for name, row in records.items()}
        for row in table[table.dataset.isin(manifest)].itertuples():
            check(expected.get((row.dataset, row.image)) == row.instances, 'Contagem da Representação 03 diverge')
        files.update({str(p): inputs.sha(p) for p in (prov, path)})
    return files


def frames(records):
    return {key: pd.concat(value, ignore_index=True) if value and isinstance(value[0], pd.DataFrame) else pd.DataFrame(value)
            for key, value in records.items()}


def collect(args, cards, gap_validation=None):
    manifest = {scope: {} for scope in ('val', *inputs.TESTS)}
    for row in inputs.read_csv(args.manifest):
        if row['role'] in manifest:
            bucket = manifest[row['role']]
            check(row['output_name'] not in bucket, 'Imagem duplicada no manifesto')
            bucket[row['output_name']] = row
    data, coverage, issues, files, memo, board = {}, [], [], {}, {}, {}
    for key in ('density', 'confidence', 'image', 'matches', 'objects', 'spatial', 'sizes', 'localization', 'gaps'):
        data[key] = []
    for card in cards:
        for scope in args.datasets:
            ref = card.validation if scope == 'validation' else card.tests.get(scope, {})
            marker = args.independent_audit_dir/card.name/scope/'completed.json'
            if scope != 'validation' and ref and not marker.is_file():
                del card.tests[scope]
                ref = {}
            record = dict(**identity(card, scope), training=bool(card.history), audit=bool(ref),
                          details=False, matches=False, full_predictions=False)
            coverage.append(record)
            if not ref:
                issues.append(dict(**identity(card, scope), part='auditoria', reason='Auditoria concluída indisponível'))
                continue
            if not any(rep in args.representations for rep in ('05', '06', '07')):
                continue
            if scope == 'validation':
                if '05' in args.representations and args.validation_audit_dir.is_dir():
                    details = validation_details(card, args, manifest['val'])
                    if details is not None:
                        per_image, confidence = details
                        record['details'] = True
                        data['density'].extend(density_rows(per_image, identity(card, scope)))
                        data['image'].append(image_frame(per_image, card, scope))
                        data['confidence'].extend(confidence)
                    else:
                        issues.append(dict(**identity(card,scope),part='detalhes',reason='Arquivo por imagem indisponível'))
                continue
            meta = identity(card, scope)
            for metric in args.metrics:
                if metric in base.PERFORMANCE:
                    complement = gap_validation is not None and card.mode=='generic'
                    validation = gap_validation.get(card.name,{}) if complement else None
                    value, reason = gap(card, scope, metric,validation=validation)
                    record_gap=dict(**meta, metric=metric, gap_pp=value, reason=reason)
                    if gap_validation is not None:
                        record_gap['validation_source'] = 'complementar_cpu' if complement else 'original'
                    data['gaps'].append(record_gap)
            try:
                key = (card.mode, card.source, scope)
                if key not in memo:
                    fprint, artifacts = evaluator.verify_test(args.data_root/card.mode/card.source, scope,
                                                              sorted(manifest[scope].values(), key=lambda row: row['output_name']),
                                                              card.mode)
                    gt = gt_records(artifacts, manifest[scope])
                    memo[key] = fprint, gt
                    for image, labels, ih, lh in artifacts:
                        files[str(image)], files[str(labels)] = ih, lh
                fprint, gt = memo[key]
                inputs.same(fprint, ref['test_sha256'], 'Fingerprint materializado do teste')
                path = marker.parent
                rows = audited_images(card, path, manifest[scope])
                record['details'] = True
                if '05' in args.representations:
                    data['confidence'].extend(confidence_rows(card, path, rows))
                    data['density'].extend(density_rows(rows, meta))
                if '05' in args.representations or '07' in args.representations:
                    data['image'].append(image_frame(rows, card, scope))
                rows, pairs, objects, predictions = native_details(card, path, manifest[scope], gt, rows, args)
                record.update(matches=True, full_predictions=not predictions.empty)
                if '05' in args.representations:
                    data['spatial'].append(spatial_counts(objects, args.grid_size, args.min_support).assign(**meta))
                if '06' in args.representations:
                    data['localization'].extend(localization_rows(pairs, meta))
                    data['sizes'].extend(size_rows(objects, pairs, meta))
                if '06' in args.representations or '07' in args.representations:
                    data['matches'].append(pairs.assign(**meta))
                    data['objects'].append(objects.assign(**meta))
                if '07' in args.representations and (card.seed in args.qualitative_seeds or card.name in args.models):
                    board[card.name, scope] = rows, pairs, objects, predictions
            except FileNotFoundError as exc:
                issues.append(dict(**meta, part='detalhes', reason=str(exc)))
            except ERRORS as exc:
                issues.append(dict(**meta, part='conflito', reason=str(exc)))
    return frames(data), pd.DataFrame(coverage), issues, files, manifest, board


def image_frame(rows, card, scope):
    data = rows[['image', 'gt_instances', 'predictions', *COUNTS]].copy().assign(**identity(card, scope))
    data['fp_per_image'], data['fn_per_image'] = data.fp, data.fn
    data['missed_gt'] = data.fn/data.gt_instances.where(data.gt_instances.gt(0))
    data['incorrect_predictions'] = data.fp/data.predictions.where(data.predictions.gt(0))
    return data


def aggregate_models(frame, groups, metrics, *, support=None):
    output = []
    if frame.empty:
        return pd.DataFrame()
    for key, data in frame.groupby(groups, sort=False, dropna=False):
        for metric in metrics:
            values = data[metric].dropna()
            row = dict(zip(groups, key if len(groups) > 1 else (key,)))
            row.update({('statistic' if 'metric' in row else 'metric'): metric}, **base.statistics(values), n=len(values), expected=len(data),
                       seeds=';'.join(map(str, data.loc[values.index, 'seed'].drop_duplicates())))
            if support:
                row[support] = int(data[support].sum())
            output.append(row)
    return pd.DataFrame(output)


def errors_by_model(images):
    if images.empty:
        return pd.DataFrame()
    return pd.DataFrame([dict(zip(META, key)) | detection_rates(rows)
                         for key, rows in images.groupby(META, sort=False)])


AUGMENTATION_CHARTS = ('pares', 'dumbbell', 'boxplot', 'diferencas', 'media_dp', 'direcao')


def augmentation_axis(ax, kind, data, metric, args, *, individual=False):
    names = [base.SOURCES[s][0] for s in args.sources]
    groups = [data[(data.source == s) & data.delta.notna()] for s in args.sources]
    positions = np.arange(len(names))
    cost = metric in base.EFFICIENCY
    titles = ('Pares ON / OFF', 'Dumbbell por seed', 'Boxplot das diferenças',
              'Diferenças individuais', 'Média ± DP amostral',
              'Aumento, empate e redução' if cost else 'Ganhos, empates e perdas')
    if kind != 'dumbbell':
        ax.set_xticks(positions, names)
    for i, (source, group) in enumerate(zip(args.sources, groups)):
        color = base.SOURCES[source][1]
        if kind in ('pares','dumbbell','diferencas'):
            for row in group.itertuples():
                slot = i+(args.seeds.index(row.seed)-(len(args.seeds)-1)/2)*.105
                if kind == 'pares':
                    ax.plot([2*i,2*i+1],[row.off,row.on],color=color,alpha=.4)
                    for j, (value, aug) in enumerate(((row.off,'off'),(row.on,'on'))):
                        base.marked(ax,2*i+j,value,row.seed,source,aug)
                elif kind == 'dumbbell':
                    ax.plot([row.off,row.on],[slot,slot],color=color,alpha=.58)
                    base.marked(ax,row.off,slot,row.seed,source,'off')
                    base.marked(ax,row.on,slot,row.seed,source,'on')
                else:
                    base.marked(ax,slot,row.delta,row.seed,source,'on')
        if kind == 'diferencas':
            ax.text(i,.97,f'{len(group)}/{len(args.seeds)}',transform=ax.get_xaxis_transform(),
                    ha='center',va='top',fontsize=10)
        if kind == 'media_dp' and len(group):
            stat=base.statistics(group.delta)
            ax.errorbar(i,stat['mean'],yerr=stat['sd'],marker='o',color=color,capsize=4)
        if kind == 'boxplot' and len(group):
            item=ax.boxplot([group.delta],positions=[i],widths=.5,patch_artist=True,manage_ticks=False)
            item['boxes'][0].set(facecolor=color,alpha=.44)
    if kind in ('boxplot','diferencas','media_dp'):
        ax.axhline(0,color='#64748B',linewidth=.7)
        ax.set_ylabel(data.unit.iloc[0])
    if kind == 'pares':
        ax.set_xticks(range(2*len(names)),[f'{name}\n{aug}' for name in names for aug in ('OFF','ON')])
        ax.set_ylim(0,100) if not cost else None
        ax.set_ylabel('%' if not cost else data.unit.iloc[0])
    if kind == 'dumbbell':
        ax.set_yticks(positions,names)
        ax.set_xlim(0,100) if not cost else None
        ax.set_xlabel('%' if not cost else data.unit.iloc[0])
    if kind == 'direcao':
        bottom=np.zeros(len(names))
        labels=('Aumento','Empate','Redução') if cost else ('Ganho','Empate','Perda')
        colors=('#D97706','#64748B','#2563EB') if cost else ('#16A34A','#64748B','#DC2626')
        for key,label,color in zip(('ganho','empate','perda'),labels,colors):
            values=np.array([int(gr.outcome.eq(key).sum()) for gr in groups])
            ax.bar(positions,values,bottom=bottom,label=label,color=color,width=.57)
            bottom += values
        ax.legend(ncols=3,fontsize=10,loc='upper center')
        ax.set_ylim(0,len(args.seeds)+1.1)
    if kind == 'pares' or (individual and kind in ('dumbbell','diferencas')):
        handles=base.seed_legend(args.seeds)
        if individual and kind in ('pares','dumbbell'):
            handles=base.aug_legend()+handles
        ax.legend(handles=handles,ncols=len(handles),fontsize=9,loc='lower center')
    ax.set_title(titles[AUGMENTATION_CHARTS.index(kind)],fontsize=12 if individual else 11)
    ax.tick_params(labelsize=11 if individual else 9)
    ax.grid(axis='y',alpha=.18)


def augmentation_plots(writer, pairs, stats, args):
    for (scope, metric), data in pairs.groupby(['evaluation', 'metric'], sort=False):
        focus = ('map50_95', 'validation' if 'validation' in args.datasets else args.datasets[0])
        if args.pilot and (metric, scope) != focus and not (args.revision_pilot and (metric,scope)==('training_time','training')):
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2), layout='constrained')
        for ax,kind in zip(axes.flat,AUGMENTATION_CHARTS):
            augmentation_axis(ax,kind,data,metric,args)
        valid = int(data.delta.notna().sum())
        writer.save(fig, REPS['04']+'/paired', f'{scope}_{metric}', title=f'{base.DATASETS.get(scope, "Treinamento")} · {METRICS[metric]}',
                    rep='04', metric=metric, dataset=scope, n=valid, expected=len(data),
                    note='Diferenças ON − OFF · valores positivos indicam aumento do indicador.',
                    priority=scope == 'validation' and metric == 'map50_95')
        if not args.pilot or args.revision_pilot:
            for kind in AUGMENTATION_CHARTS:
                fig,ax=plt.subplots(figsize=(12.8,7.2),layout='constrained')
                augmentation_axis(ax,kind,data,metric,args,individual=True)
                writer.save(fig,REPS['04']+'/individual',f'{scope}_{metric}_{kind}',
                            title=f'{base.DATASETS.get(scope,"Treinamento")} · {METRICS[metric]}',rep='04',
                            metric=metric,dataset=scope,n=valid,expected=len(data),note='Comparação pareada ON − OFF.',
                            priority=scope=='validation' and metric=='map50_95')
    if args.pilot:
        return
    for metric in args.metrics:
        if metric not in base.PERFORMANCE:
            continue
        sample = stats[stats.metric.eq(metric)]
        row = heatmap(sample, args.sources, args.datasets, 'mean', label='Diferença média (pp)',
                      row_name='source', symmetric=True)
        writer.save(row, REPS['04']+'/heatmaps', f'diferencas_{metric}', title=f'Augmentation ON − OFF · {METRICS[metric]}',
                    rep='04', metric=metric, dataset=';'.join(args.datasets), n=int(sample.n.sum()),
                    expected=int(sample.expected.sum()))


def heatmap(data, rows, columns, key, *, label, row_name, symmetric=False):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
    table = data.pivot(index=row_name, columns='evaluation', values=key).reindex(index=rows, columns=columns)
    matrix = table.to_numpy(dtype=float)
    scale = max(float(np.nanmax(np.abs(matrix))), .1) if np.isfinite(matrix).any() else 1
    cmap = plt.colormaps['RdBu' if symmetric else 'viridis'].with_extremes(bad='#E2E8F0')
    mesh = ax.pcolormesh(matrix, vmin=-scale if symmetric else 0, vmax=scale if symmetric else 100,
                         cmap=cmap, shading='flat')
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(columns))+.5, [base.DATASETS[c] for c in columns])
    ax.set_yticks(np.arange(len(rows))+.5, [base.SOURCES[r][0] if r in base.SOURCES else r for r in rows])
    sizes = data.pivot(index=row_name, columns='evaluation', values='n').reindex(index=rows, columns=columns)
    for i, j in np.ndindex(matrix.shape):
        value, n = matrix[i, j], sizes.iloc[i,j]
        shade = cmap(mesh.norm(value))[:3] if np.isfinite(value) else (1,1,1)
        ax.text(j+.5, i+.5, f'{base.pt_number(value)}\nn={int(n)}' if np.isfinite(value) else '—', fontsize=9,
                color='white' if np.dot(shade, [.21,.71,.08]) < .45 else '#0F172A', ha='center', va='center')
    bar = fig.colorbar(mesh, ax=ax, label=label)
    bar.solids.set_rasterized(False)
    if 'validation' in columns and len(columns)>1:
        ax.axvline(columns.index('validation')+1, color='white', linewidth=2)
    if 'test_blue' in columns:
        fig.supxlabel(base.BLUE_NOTE, fontsize=8)
    return fig


def generalization_plots(writer, raw, stats, detailed, args):
    for metric in (m for m in args.metrics if m in base.PERFORMANCE):
        sample = stats[stats.metric.eq(metric)].copy()
        sample['config'] = [f'{base.SOURCES[s][0]} {a.upper()}' for s, a in zip(sample.source, sample.augmentation)]
        order = [f'{base.SOURCES[s][0]} {a.upper()}' for s, a in base.labels(args)]
        if not args.pilot or metric == 'map50_95':
            fig = heatmap(sample, order, args.datasets, 'mean', label='Média (%)', row_name='config')
            writer.save(fig, REPS['05']+'/transfer', f'perfil_{metric}', title=f'Transferência · {METRICS[metric]}',
                        rep='05', metric=metric, dataset=';'.join(args.datasets), n=int(sample.n.sum()),
                        expected=int(sample.expected.sum()), priority=metric == 'map50_95')
        if args.pilot:
            continue
        fig, axes = datasets.panel(len(args.sources), 3)
        for ax, source in zip(axes, args.sources):
            view = raw[(raw.source == source) & (raw.metric == metric)]
            series = sample[sample.source == source]
            for aug, offset in [('off', -.11), ('on', .11)]:
                if args.augmentation not in ('both', aug):
                    continue
                values = series[series.augmentation == aug].set_index('evaluation').reindex(args.datasets)
                x = np.arange(len(args.datasets))+offset
                ax.errorbar(x, values['mean'], yerr=values.sd.astype(float), marker='o', color=base.SOURCES[source][1],
                            linestyle='-' if aug == 'on' else '--', markerfacecolor=base.SOURCES[source][1] if aug == 'on' else 'white',
                            label=aug.upper(), capsize=3)
                for i, scope in enumerate(args.datasets):
                    for row in view[(view.evaluation == scope) & (view.augmentation == aug)].dropna(subset=['value']).itertuples():
                        base.marked(ax, x[i]+(args.seeds.index(row.seed)-(len(args.seeds)-1)/2)*.035,
                                    row.value, row.seed, source, aug, alpha=.65)
            ax.set(ylim=(0,100), title=base.SOURCES[source][0], ylabel='Percentual (%)')
            ax.set_xticks(range(len(args.datasets)), [base.DATASETS[d] for d in args.datasets], rotation=26, ha='right')
            ax.legend(fontsize=8)
        writer.save(fig, REPS['05']+'/profiles', f'origens_{metric}', title=f'Perfil por origem e augmentation · {METRICS[metric]}',
                    rep='05', metric=metric, dataset=';'.join(args.datasets),
                    n=int(sample.n.sum()), expected=int(sample.expected.sum()),
                    note=base.BLUE_NOTE if 'test_blue' in args.datasets else '')
        gaps = detailed['gaps']
        if len(gaps) and len(valid := gaps[gaps.metric.eq(metric)].dropna(subset=['gap_pp'])):
            valid = valid.assign(config=[f'{base.SOURCES[s][0]} {a.upper()}' for s,a in zip(valid.source,valid.augmentation)])
            chart_data = valid.groupby(['config','evaluation']).gap_pp.agg(mean='mean',n='count').reset_index()
            scopes = [scope for scope in args.datasets if scope in inputs.TESTS]
            fig = heatmap(chart_data, order, scopes, 'mean', label='Teste − validação (pp)',row_name='config',symmetric=True)
            writer.save(fig,REPS['05']+'/gaps',f'gap_{metric}',title=f'Gap descritivo · {METRICS[metric]}',rep='05',
                        metric=metric,dataset=';'.join(scopes),n=len(valid),expected=len(order)*len(args.seeds)*len(scopes))
    if args.pilot:
        if args.revision_pilot:
            scope=next((d for d in args.datasets if d in inputs.TESTS),None)
            if scope:
                detail_plot(writer,detailed,scope,args)
        return
    for scope in args.datasets:
        detail_plot(writer, detailed, scope, args)


def detail_plot(writer, detailed, scope, args):
    density, conf, per_image, spatial = (detailed[name] for name in ('density','confidence','image','spatial'))
    expected = len(base.labels(args))*len(args.seeds)
    if not density.empty:
        data = density[density.evaluation.eq(scope)]
        if len(data):
            support = density_tick_labels(data, args.min_density_images)
            fig, axes = datasets.panel(4, 2)
            for ax, key, caption in zip(axes, (*SCORES, 'fp_per_image'),
                    ('Precision operacional (%)','Recall operacional (%)','F1 operacional (%)','FP por imagem')):
                for (s,a), rows in data.groupby(['source','augmentation'], sort=False):
                    metric_rows = rows[rows.images.ge(args.min_density_images)]
                    mean = metric_rows.groupby('density')[key].mean().reindex(datasets.DENSITY_NAMES)
                    ax.plot(range(len(mean)), mean* (100 if key in SCORES else 1), label=f'{base.SOURCES[s][0]} {a.upper()}',
                            color=base.SOURCES[s][1], linestyle='-' if a=='on' else '--', marker='o',
                            markerfacecolor=base.SOURCES[s][1] if a=='on' else 'white', ms=4)
                if key in SCORES:
                    ax.set_ylim(0, 100)
                ax.set_xticks(range(len(datasets.DENSITY_NAMES)), support, fontsize=9)
                ax.set_title(caption)
            axes[-1].legend(fontsize=9)
            writer.save(fig, REPS['05']+'/density', scope, title=f'Densidade · {base.DATASETS[scope]}',
                        rep='05', metric='density', dataset=scope, n=data.run.nunique(), expected=expected,
                        note=f'n = imagens por faixa e modelo · * suporte abaixo de {args.min_density_images}.')
    if not conf.empty and not args.revision_pilot:
        data = conf[conf.evaluation.eq(scope)]
        if len(data):
            for fields, name in [(SCORES,'metricas'), (COUNTS,'contagens')]:
                fig, axes = datasets.panel(6,3)
                fixed = data[data.threshold_type.eq('fixed')]
                optimal = data[data.threshold_type.eq('validation_optimal')]
                for j, (key, title) in enumerate(zip(fields, ['Precision','Recall','F1'] if fields == SCORES else COUNTS)):
                    multiplier = 100 if fields == SCORES else 1
                    for (s,a), group in fixed.groupby(['source','augmentation'], sort=False):
                        mean = group.groupby('confidence')[key].mean().sort_index()
                        marker_face = base.SOURCES[s][1] if a=='on' else 'white'
                        axes[j].plot(mean.index, mean*multiplier, marker='o', color=base.SOURCES[s][1],
                                     markerfacecolor=marker_face, linestyle='-' if a=='on' else '--', ms=3)
                        op = optimal[(optimal.source==s)&(optimal.augmentation==a)]
                        for row in op.dropna(subset=[key]).itertuples():
                            base.marked(axes[j+3], row.confidence, getattr(row,key)*multiplier, row.seed,s,a)
                    for ax, tag in [(axes[j], 'fixos'), (axes[j+3], 'operacional')]:
                        ax.set(title=f'{title} · {tag}', xlabel='Confiança')
                        if fields == SCORES:
                            ax.set(ylim=(0,100), ylabel='%')
                writer.save(fig, REPS['05']+'/confidence', f'{scope}_{name}', title=f'Sensibilidade ao limiar · {base.DATASETS[scope]}',
                            rep='05', metric=name, dataset=scope, n=data.run.nunique(), expected=expected,
                            note='O limiar operacional de cada modelo foi selecionado na validação.')
            for key in SCORES:
                labels = [f'{base.SOURCES[s][0]} {a.upper()}' for s,a in base.labels(args)]
                order = [*sorted(data.loc[data.threshold_type.eq('fixed'),'confidence'].unique()), 'operacional']
                values = data.assign(config=[f'{base.SOURCES[s][0]} {a.upper()}' for s,a in zip(data.source,data.augmentation)],
                    threshold=np.where(data.threshold_type.eq('fixed'), data.confidence.astype(str), 'operacional'))
                mesh = values.pivot_table(index='config',columns='threshold',values=key).reindex(index=labels,columns=list(map(str,order)))*100
                fig, ax = plt.subplots(figsize=(12.8,7.2),layout='constrained')
                chart = ax.pcolormesh(mesh.to_numpy(), cmap=plt.colormaps['viridis'].with_extremes(bad='#E2E8F0'),
                                      vmin=0,vmax=100)
                ax.invert_yaxis()
                ax.set_yticks(np.arange(len(labels))+.5, labels)
                ax.set_xticks(np.arange(len(order))+.5, [str(n).replace('.',',') for n in order])
                fig.colorbar(chart,ax=ax,label='%').solids.set_rasterized(False)
                writer.save(fig,REPS['05']+'/confidence',f'{scope}_heatmap_{key}',title=f'{METRICS[key]} · {base.DATASETS[scope]}',
                            rep='05',metric=key,dataset=scope,n=data.run.nunique(),expected=expected)
    if not args.revision_pilot and not per_image.empty and len(data := per_image[per_image.evaluation.eq(scope)]):
        fig, axes = datasets.panel(4,2)
        group_order = base.labels(args)
        for ax, key, title in zip(axes, ('fp','fn','missed_gt','incorrect_predictions'),
                          ('FP por imagem','FN por imagem','GTs perdidos (%)','Previsões incorretas (%)')):
            percent = key not in ('fp','fn')
            values = [data.loc[(data.source==s)&(data.augmentation==a),key].dropna() * (100 if percent else 1)
                      for s,a in group_order]
            paint_boxes(ax, values, group_order)
            ax.set_title(title)
        writer.save(fig,REPS['05']+'/errors',scope,title=f'Distribuição de erros · {base.DATASETS[scope]}',
                    rep='05',metric='errors',dataset=scope,n=data.run.nunique(),expected=expected,
                    note='Distribuição descritiva por imagem e modelo. Denominadores vazios são omitidos.')
    if not spatial.empty and len(data := spatial[spatial.evaluation.eq(scope)]):
        grid = args.grid_size
        pooled = data.groupby(['row','col'])[['gt','tp','fn']].sum().reset_index()
        pooled['recall'] = 100*pooled.tp/pooled['gt'].where(pooled['gt']>=args.min_support)
        pooled['fn_rate'] = 100*pooled.fn/pooled['gt'].where(pooled['gt']>=args.min_support)
        fig, axes = datasets.panel(5,3)
        for ax, key, title in zip(axes, ('gt','tp','fn','recall','fn_rate'),
                                  ('GTs','TPs','FNs','Recall (%)','Taxa de FN (%)')):
            spatial_axis(fig, ax, pooled[key].to_numpy().reshape((grid,grid)), title,
                         limit=100 if key in ('recall','fn_rate') else None)
        writer.save(fig,REPS['05']+'/spatial',scope,title=f'Recall espacial · {base.DATASETS[scope]}',
                    rep='05',metric='recall_spatial',dataset=scope,n=data.run.nunique(),expected=expected,
                    note=f'Exposições GT somadas entre modelos; mínimo {args.min_support} por célula. Origem superior esquerda.')
        by_config = spatial_configurations(data,args.min_support)
        fig,axes=datasets.panel(len(base.labels(args)),3)
        for ax,(source,aug) in zip(axes,base.labels(args)):
            view=by_config[(by_config.source==source)&(by_config.augmentation==aug)]
            matrix=view.recall_pct.to_numpy().reshape(grid,grid) if len(view) else np.full((grid,grid),np.nan)
            mesh=spatial_axis(fig,ax,matrix,f'{base.SOURCES[source][0]} {aug.upper()}',limit=100,colorbar=False)
        fig.colorbar(mesh,ax=axes,shrink=.8,label='Recall (%)').solids.set_rasterized(False)
        writer.save(fig,REPS['05']+'/spatial',f'{scope}_configuracoes',
                    title=f'Recall espacial por configuração · {base.DATASETS[scope]}',rep='05',
                    metric='recall_spatial_by_configuration',dataset=scope,n=data.run.nunique(),expected=expected,
                    note=f'Escala comum de 0 a 100%. Cinza: menos de {args.min_support} exposições GT na célula.')


def density_tick_labels(data, minimum):
    coverage=data.groupby('density').images.agg(['min','max']).reindex(datasets.DENSITY_NAMES)
    labels=[]
    for band, (low,high) in zip(datasets.DENSITY_NAMES, coverage.itertuples(index=False,name=None)):
        text='—' if pd.isna(low) else str(int(low)) if low==high else f'{int(low)}–{int(high)}'
        labels.append(f'{band}\nn={text}' + ('*' if pd.notna(low) and low<minimum else ''))
    return labels


def spatial_configurations(data, minimum):
    if data.empty:
        return pd.DataFrame()
    pooled=data.groupby(['evaluation','source','augmentation','row','col'],sort=True)[['gt','tp','fn']].sum().reset_index()
    pooled['recall_pct']=100*pooled.tp/pooled['gt'].where(pooled['gt']>=minimum)
    return pooled


def spatial_axis(fig, ax, matrix, title, limit=None, colorbar=True):
    edges = np.linspace(0,1,len(matrix)+1)
    mesh = ax.pcolormesh(edges,edges,np.ma.masked_invalid(matrix),
                        cmap=plt.colormaps['viridis'].with_extremes(bad='#E2E8F0'),vmin=0,vmax=limit)
    ax.set(ylim=(1,0),xlim=(0,1),title=title,aspect='equal')
    if colorbar:
        fig.colorbar(mesh,ax=ax,shrink=.75).solids.set_rasterized(False)
    return mesh


def paint_boxes(ax, values, order):
    plots = ax.boxplot(values, patch_artist=True, showfliers=True, flierprops={'markersize': 2,'alpha':.35})
    for patch,(s,a) in zip(plots['boxes'],order):
        color = base.SOURCES[s][1]
        patch.set(edgecolor=color,facecolor=color if a=='on' else 'white',hatch=None if a=='on' else '//')
    ax.set_xticks(range(1,len(order)+1),[f'{base.SOURCES[s][0]}\n{a.upper()}' for s,a in order],fontsize=8)
    ax.grid(axis='y',alpha=.2)


def localization_plots(writer, data, args):
    pairs, stats, sizes = (data[name] for name in ('matches','localization','sizes'))
    if stats.empty:
        return
    expected = len(base.labels(args))*len(args.seeds)
    scopes = [scope for scope in args.datasets if scope in inputs.TESTS and scope in stats.evaluation.unique()]
    regions_by_scope={scope:loc_cells(pairs[pairs.evaluation.eq(scope)],args.grid_size,args.min_support)
                      for scope in scopes}
    shared_error_limit=spatial_error_limit(regions_by_scope)
    for scope in scopes[:1] if args.pilot else scopes:
        selected = pairs[pairs.evaluation.eq(scope)]
        centers = stats[(stats.evaluation.eq(scope)) & stats.metric.eq('center_px') & stats.weighting.eq('instância')]
        totals = sizes[sizes.evaluation.eq(scope)].groupby('run').agg(gt=('gt','sum'),tp=('tp','sum'))
        view = centers.merge(totals,on='run')
        fig, axes = datasets.panel(4,2)
        group_order = base.labels(args)
        shared_edges = np.histogram_bin_edges(selected.center_px, bins=24)
        for s,a in group_order:
            sub = selected[(selected.source==s) & (selected.augmentation==a)]
            color = base.SOURCES[s][1]
            name = f'{base.SOURCES[s][0]} {a.upper()}'
            for ax, key, edges in [(axes[0],'center_px',shared_edges),(axes[2],'iou',np.linspace(.5,1,21))]:
                _, pct = datasets.frequencies(sub[key], edges)
                ax.stairs(pct, edges, color=color, linestyle='-' if a=='on' else '--', label=name)
                ax.set_ylabel('Pares por faixa (%)')
        paint_boxes(axes[1], [view.loc[(view.source==s)&(view.augmentation==a),'mean'].dropna() for s,a in group_order],group_order)
        for row in view.dropna(subset=['mean']).itertuples():
            if row.gt:
                base.marked(axes[3], 100*row.tp/row.gt,row.mean,row.seed,row.source,row.augmentation)
        axes[3].set(xlim=(0,100),xlabel='Recall operacional (%)',ylabel='Erro médio (px)')
        axes[0].set_xlabel('Erro de centro (px originais)')
        axes[1].set_ylabel('Média por modelo (px originais)')
        axes[2].set_xlabel('IoU auditado')
        for ax,title in zip(axes,('Erro euclidiano dos pares','Distribuição das médias por seed','IoU dos pares','Recall × erro de centro')):
            ax.set_title(title)
        axes[2].legend(fontsize=7,ncols=2)
        writer.save(fig,REPS['06']+'/center',scope,title=f'Localização espacial · {base.DATASETS[scope]}',
                    rep='06',metric='center_px;iou;recall',dataset=scope,n=centers.run.nunique(),expected=expected,
                    note='Erros condicionados aos TPs. Histogramas juntam os pares; boxplot e dispersão usam um valor por modelo.',
                    priority=True)
        if not args.pilot or args.revision_pilot:
            fig,axes=datasets.panel(2,2)
            edges=np.linspace(0,5,26)
            for s,a in group_order:
                values=selected.loc[(selected.source==s)&(selected.augmentation==a),'center_px']
                color=base.SOURCES[s][1]
                style='-' if a=='on' else '--'
                name=f'{base.SOURCES[s][0]} {a.upper()}'
                axes[0].stairs(near_zero_percent(values,edges),edges,color=color,linestyle=style,label=name)
                x,y=datasets.ecdf(values)
                axes[1].step(x,y,where='post',color=color,linestyle=style,label=name)
            for ax,title,ylabel in zip(axes,('Frequência por faixa','Distribuição acumulada'),
                                           ('% de todos os TPs','% acumulado de todos os TPs')):
                ax.set(xlim=(0,5),title=title,xlabel='Erro de centro (px originais)',ylabel=ylabel)
                ax.legend(fontsize=9)
            axes[1].set_ylim(0,100)
            writer.save(fig,REPS['06']+'/center',f'{scope}_zoom_0_5',
                        title=f'Erros próximos de zero · {base.DATASETS[scope]}',rep='06',
                        metric='center_px',dataset=scope,n=centers.run.nunique(),expected=expected,
                        note='Janela de 0 a 5 px. O denominador inclui todos os TPs, também fora da janela.')
            matrix=regions_by_scope[scope].mean_px.to_numpy().reshape(args.grid_size,args.grid_size)
            fig,ax=plt.subplots(figsize=(12.8,7.2),layout='constrained')
            spatial_axis(fig,ax,matrix,'Erro de centro médio (px)',limit=shared_error_limit)
            writer.save(fig,REPS['06']+'/spatial',scope,title=f'Erro espacial dos TPs · {base.DATASETS[scope]}',
                        rep='06',metric='center_px',dataset=scope,n=centers.run.nunique(),expected=expected,
                        note=f'Escala comum de 0 a {base.pt_number(shared_error_limit)} px nos testes selecionados. '
                             f'Mínimo de {args.min_support} pares por célula.')
        if args.pilot:
            continue
        fig, axes = datasets.panel(4,2)
        normalized = [('center_px','Pixels originais'),('center_diagonal','Fração da diagonal'),
                      ('center_bbox','Fração da dimensão equivalente GT')]
        for ax,(metric,title) in zip(axes,normalized):
            for s,a in group_order:
                rows = selected[(selected.source==s)&(selected.augmentation==a)]
                x,y = datasets.ecdf(rows[metric])
                ax.step(x,y,where='post',color=base.SOURCES[s][1],linestyle='-' if a=='on' else '--',
                        label=f'{base.SOURCES[s][0]} {a.upper()}')
            ax.set(title=title,ylim=(0,100),ylabel='Acumulado (%)')
        axes[0].legend(fontsize=7,ncols=2)
        for (s,a), rows in selected.groupby(['source','augmentation'],sort=False):
            axes[3].scatter(rows.dx,rows.dy,color=base.SOURCES[s][1] if a=='on' else 'none',
                            edgecolor=base.SOURCES[s][1],linewidth=.3,s=9,alpha=.35)
        axes[3].axhline(0,c='#64748B',lw=.6)
        axes[3].axvline(0,c='#64748B',lw=.6)
        axes[3].set(title='Erros assinados',xlabel='ΔX (px)',ylabel='ΔY (px)')
        writer.save(fig,REPS['06']+'/center',f'{scope}_ecdf',title=f'Erros de localização · {base.DATASETS[scope]}',
                    rep='06',metric='center_px;center_diagonal;center_bbox;dx;dy',dataset=scope,
                    n=centers.run.nunique(),expected=expected)
        fig, axes = datasets.panel(4,2)
        by_size = sizes[sizes.evaluation.eq(scope)]
        for ax, (key,title) in zip(axes,[('recall','Recall (%)'),('iou_mean','IoU médio'),
                                       ('center_px_mean','Erro médio (px originais)'),('center_bbox_mean','Erro relativo à caixa GT')]):
            for (s,a), rows in by_size.groupby(['source','augmentation'],sort=False):
                avg = rows.groupby('size')[key].mean().reindex(datasets.SIZE_NAMES)
                ax.plot(range(len(avg)),avg*(100 if key=='recall' else 1),color=base.SOURCES[s][1],
                        linestyle='-' if a=='on' else '--',marker='o',ms=4,
                        markerfacecolor=base.SOURCES[s][1] if a=='on' else 'white',
                        label=f'{base.SOURCES[s][0]} {a.upper()}')
            ax.set_xticks(range(len(datasets.SIZE_NAMES)),datasets.SIZE_NAMES)
            ax.set(title=title,xlabel='Dimensão equivalente GT · entrada 960 px')
            if key=='recall':
                ax.set_ylim(0,100)
        axes[-1].legend(fontsize=7,ncols=2)
        writer.save(fig,REPS['06']+'/size',scope,title=f'Cobertura e localização por tamanho · {base.DATASETS[scope]}',
                    rep='06',metric='size',dataset=scope,n=centers.run.nunique(),expected=expected,
                    note='Recall inclui todos os GTs da faixa. Erro e IoU incluem apenas os pares.')
        if selected.width_error_px.notna().any():
            fig,axes = datasets.panel(3,3)
            for ax,key,title in zip(axes,('width_error_px','height_error_px','area_ratio'),
                                    ('Erro absoluto de largura (px)','Erro absoluto de altura (px)','Área prevista / GT')):
                paint_boxes(ax,[selected.loc[(selected.source==s)&(selected.augmentation==a),key].dropna()
                                for s,a in group_order],group_order)
                ax.set_title(title)
            coverage = selected.loc[selected.width_error_px.notna(),'run'].nunique()
            writer.save(fig,REPS['06']+'/dimensions',scope,title=f'Dimensões previstas · {base.DATASETS[scope]}',
                        rep='06',metric='width;height;area',dataset=scope,n=coverage,expected=expected)


def loc_cells(pairs, grid, minimum):
    rows = pairs.assign(row=np.minimum((pairs.y*grid).astype(int),grid-1),
                        col=np.minimum((pairs.x*grid).astype(int),grid-1))
    index = pd.MultiIndex.from_product((range(grid),range(grid)),names=['row','col'])
    result = rows.groupby(['row','col']).center_px.agg(['count','mean']).reindex(index)
    result['count'] = result['count'].fillna(0).astype(int)
    result['mean_px'] = result['mean'].where(result['count'].ge(minimum))
    return result.drop(columns='mean').reset_index()


def spatial_error_limit(regions):
    finite=[value for region in regions.values() for value in region.mean_px.dropna()]
    return max(max(finite,default=1.),.001)


def near_zero_percent(values, edges):
    counts=np.histogram(values,bins=edges)[0]
    return counts*(100/len(values)) if len(values) else np.full(len(counts),np.nan)


def select_examples(images, criterion, n, seed):
    data = images.sort_values('image').reset_index(drop=True)
    if criterion in ('random','appearance'):
        idx = np.random.default_rng(seed).choice(len(data), min(n,len(data)), replace=False)
        return data.iloc[idx]
    key, ascending = {
        'high_density':('gt_instances',False),'low_density':('gt_instances',True),'small':('smallest',True),
        'tp':('tp',False),'fp':('fp',False),'fn':('fn',False),'high_error':('mean_error',False),'low_error':('mean_error',True),
        'success':('success',False),'difference':('difference',False),'overlap':('overlap',False),
    }[criterion]
    data = data.dropna(subset=[key])
    if criterion in ('tp','fp','fn','success','difference','overlap'):
        data = data[data[key].gt(0)]
    return data.sort_values(key, ascending=ascending, kind='stable').head(n)


def board_metrics(selected):
    rows, pairs, objects = ([data[i] for _,data in selected] for i in range(3))
    joined = pd.concat(rows)
    shared = set.intersection(*(set(row.image) for row in rows))
    counts = joined.groupby('image').agg(gt_instances=('gt_instances','first'),tp=('tp','mean'),fp=('fp','mean'),fn=('fn','mean'))
    counts['success'] = joined.assign(perfect=(joined.fp+joined.fn).eq(0) & joined.tp.gt(0)).groupby('image').perfect.mean()
    counts['difference'] = joined.assign(errors=joined.fp+joined.fn).groupby('image').errors.agg(lambda v: v.max()-v.min())
    counts['mean_error'] = pd.concat(pairs).groupby('image').center_px.mean()
    counts['smallest'] = pd.concat(objects).groupby('image').size960.min()
    counts['overlap'] = pd.Series({name: int(overlapping_gt(gt) is not None)
                                  for name, gt in objects[0].groupby('image')})
    return counts.loc[sorted(shared)].reset_index()


def bounds_for(box, width, height):
    return ((box.x-box.w/2)*width,(box.y-box.h/2)*height,box.w*width,box.h*height)


def zoom_region(selected, image, criterion, width, height):
    for _,(per_image,pairs,objects,predictions) in selected:
        gt = objects[objects.image.eq(image)]
        hits = pairs[pairs.image.eq(image)]
        if criterion=='fp' and len(predictions):
            fps = predictions[predictions.image.eq(image)&predictions.status.eq('FP')]
            if len(fps):
                b=fps.iloc[0]
                box=(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1)
                break
        if criterion=='fn':
            gt = gt[~gt.detected]
        if criterion in ('high_error','low_error') and len(hits):
            hit=hits.loc[hits.center_px.idxmax() if criterion=='high_error' else hits.center_px.idxmin()]
            x,y,w,h=bounds_for(hit,width,height)
            x0,y0=min(x,hit.pred_center_x),min(y,hit.pred_center_y)
            box=(x0,y0,max(x+w,hit.pred_center_x)-x0,max(y+h,hit.pred_center_y)-y0)
            break
        if criterion in ('small','fn','overlap') and len(gt):
            if criterion == 'overlap':
                b = overlapping_gt(gt)
                if b is None:
                    continue
            else:
                b=gt.loc[gt.size960.idxmin()]
            box=bounds_for(b,width,height)
            break
    else:
        return None
    x,y,w,h=box
    mw,mh=max(w,35),max(h,35)
    return max(0,x-mw),min(width,x+w+mw),max(0,y-mh),min(height,y+h+mh)


def overlapping_gt(gt):
    records = list(gt.itertuples())
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if abs(a.x-b.x)<(a.w+b.w)/2 and abs(a.y-b.y)<(a.h+b.h)/2:
                return a
    return None


def draw_board(img, image, selected, cards, scope, crop=None):
    h,w=img.shape[:2]
    chart=plt.figure(figsize=(12.8,7.2),layout='constrained')
    grid=chart.add_gridspec((len(selected)+1)//2,3,width_ratios=(1.1,1,1))
    axes=[chart.add_subplot(grid[:,0]),*(chart.add_subplot(grid[i//2,i%2+1]) for i in range(len(selected)))]
    gt=selected[0][1][2]
    entries=[(None, (None,None,gt,pd.DataFrame())),*selected]
    for ax,(run,(counts,pairs,boxes,predictions)) in zip(axes,entries):
        ax.imshow(img)
        ax.set_axis_off()
        part=boxes[boxes.image.eq(image)]
        for b in part.itertuples():
            status='GT' if run is None else 'TP' if b.detected else 'FN'
            ax.add_patch(Rectangle(bounds_for(b,w,h)[:2],*bounds_for(b,w,h)[2:],fill=False,
                                   edgecolor=COLORS[status],lw=.95,linestyle='--' if run is not None else '-'))
        if run is None:
            title=f'GT · {len(part)} anotações'
        else:
            counters=counts.set_index('image').loc[image]
            matched=pairs[pairs.image.eq(image)]
            predicted=predictions[predictions.image.eq(image)] if not predictions.empty else predictions
            if not predicted.empty:
                for b in predicted.itertuples():
                    ax.add_patch(Rectangle((b.x1,b.y1),b.x2-b.x1,b.y2-b.y1,
                                           fill=False,edgecolor=COLORS[b.status],lw=.9))
            else:
                ax.scatter(matched.pred_center_x,matched.pred_center_y,c=COLORS['TP'],marker='+',s=13,linewidth=.65)
            card=cards[run]
            scores=operational(counters.tp,counters.fp,counters.fn)
            text=' / '.join('—' if v is None else f'{base.pt_number(v*100,1)}%' for v in scores.values())
            title=(f'{base.SOURCES[card.source][0]} {card.augmentation.upper()} · seed {card.seed}'
                   f' · conf. {base.pt_number(float(card.tests[scope]["confidence"]),3)}\n'
                   f'GT {counters.gt_instances} · TP {counters.tp} · FP {counters.fp} · FN {counters.fn}\n'
                   f'P/R/F1 {text}')
        ax.set_title(title,fontsize=10,pad=4)
        if crop:
            ax.set(xlim=crop[:2],ylim=(crop[3],crop[2]))
    full = all(not payload[3].empty for _,payload in selected)
    footer='Referência: caixa GT cinza. Nos modelos: GT pareado em verde tracejado, FN em vermelho tracejado.'
    footer+= ('\nCaixa prevista contínua: TP verde, FP âmbar.' if full else
              '\nCruz verde: centro previsto. Caixa contínua: previsão com cantos disponíveis. FP sem coordenadas: apenas contagem.')
    chart.supxlabel(footer+(' · Recorte ampliado para apresentação.' if crop else ''),fontsize=9)
    return chart, full


def qualitative_plots(writer, board, cards, manifest, args, files, output):
    rows=[]
    by_name={card.name:card for card in cards}
    scope_list=[scope for scope in args.datasets if scope in inputs.TESTS]
    if args.pilot:
        scope_list=scope_list[:1]
    pdf_path=output/writer.mode/REPS['07']/'apendice_qualitativo.pdf'
    pdf_path.parent.mkdir(parents=True,exist_ok=True)
    replay = pd.read_csv(args.qualitative_selection) if args.qualitative_selection else pd.DataFrame()
    if args.qualitative_selection:
        files[str(args.qualitative_selection)]=inputs.sha(args.qualitative_selection)
        keys=['run','dataset','image','criterion','variant']
        check(not replay.duplicated(keys).any(),'Seleção qualitativa de referência contém duplicatas')
    with (PdfPages(pdf_path) if 'pdf' in args.formats and not args.pilot else nullcontext()) as appendix:
        for scope in scope_list:
            selected=[(name,payload) for (name,test),payload in board.items() if test==scope and name in by_name
                      and (not args.models or name in args.models)]
            if args.best_validation:
                selected=sorted((item for item in selected if base.CURVE_COLUMNS['map50_95'] in by_name[item[0]].peak),
                                key=lambda item: (-by_name[item[0]].peak[base.CURVE_COLUMNS['map50_95']],item[0]))[:1]
            if not selected:
                continue
            table=board_metrics(selected)
            if args.images:
                check(set(args.images)<=set().union(*(set(m) for m in manifest.values())),
                      'Identificador de imagem não existe no manifesto')
                table=table[table.image.isin(args.images)]
            criteria=('random','small') if args.revision_pilot else ('random',) if args.pilot else args.criteria
            for criterion in criteria:
                if criterion=='appearance' and scope!='test_blue':
                    continue
                prior = replay[(replay.dataset==scope)&(replay.criterion==criterion)] if len(replay) else replay
                if args.qualitative_selection:
                    named = list(dict.fromkeys(prior.image))
                    if args.images:
                        named = [name for name in named if name in args.images]
                    if args.pilot:
                        named = named[:1]
                    check(set(named)<=set(table.image),'Imagem da seleção aprovada indisponível na cobertura atual')
                    chosen=table.set_index('image').loc[named].reset_index()
                else:
                    chosen=select_examples(table,criterion,1 if args.pilot else args.examples,args.selection_seed)
                for selection in chosen.itertuples():
                    name=selection.image
                    original=datasets.original_path(args,manifest[scope][name])
                    digest=inputs.sha(original)
                    inputs.same(digest,manifest[scope][name]['file_sha256'],'Imagem original da prancha')
                    files[str(original)]=digest
                    with Image.open(original) as source:
                        img=np.asarray(source.convert('RGB'))
                    crop=zoom_region(selected,name,criterion,img.shape[1],img.shape[0])
                    title=f'{base.DATASETS[scope]} · {name} · {criterion_name(criterion)}'
                    variants=[('quadro',None),('recorte',crop)] if crop and (not args.pilot or args.revision_pilot) else [('quadro',None)]
                    approved = prior[prior.image==name] if len(prior) else prior
                    if args.qualitative_selection:
                        check(set(approved.sha256)=={digest},'SHA da imagem diverge da seleção aprovada')
                        check(set(approved.run)=={model for model,_ in selected},'Modelos divergem da seleção aprovada')
                        check(set(approved.variant)=={variant for variant,_ in variants},'Variantes divergem da seleção aprovada')
                    ordered=sorted(selected,key=lambda item:(tuple(base.SOURCES).index(by_name[item[0]].source),
                                                               args.seeds.index(by_name[item[0]].seed),by_name[item[0]].augmentation))
                    for variant, zoom in variants:
                        # Limita cada página a seis modelos; as imagens permanecem iguais.
                        for page in range(0,len(ordered),6):
                            cohort=ordered[page:page+6]
                            fig,full=draw_board(img,name,cohort,by_name,scope,zoom)
                            if appendix:
                                fig.suptitle(title+(' · Recorte' if zoom else ''),fontweight='bold')
                                appendix.savefig(fig,dpi=args.dpi)
                            filename=f'{scope}_{criterion}_{Path(name).stem}_{variant}_{page//6+1}'
                            writer.save(fig,REPS['07']+'/boards',filename,title=title,rep='07',metric='qualitative',
                                dataset=scope,n=len(cohort),expected=len(cohort),priority=criterion=='random' and page==0,
                                preliminary=not full)
                            for model,payload in cohort:
                                recorded_seed=(approved.selection_seed.iloc[0] if len(approved) else args.selection_seed)
                                rows.append(dict(run=model,dataset=scope,image=name,criterion=criterion,
                                   selection_seed=recorded_seed if criterion in ('random','appearance') else None,
                                   directed=criterion not in ('random','appearance'),file=filename,variant=variant,
                                   gt=selection.gt_instances,confidence=by_name[model].tests[scope]['confidence'],
                                   full_predictions=not payload[3].empty,
                                   group=manifest[scope][name]['group'],sha256=digest))
    return pd.DataFrame(rows)


def criterion_name(criterion):
    return dict(random='Amostra aleatória', appearance='Aparência · amostra aleatória', high_density='Alta densidade',
                low_density='Baixa densidade', small='Objetos pequenos', tp='Verdadeiros positivos',fp='Falsos positivos', fn='Falsos negativos',
                high_error='Alto erro de centro', low_error='Baixo erro de centro',success='Casos de sucesso',
                difference='Diferenças entre modelos', overlap='Caixas GT sobrepostas na imagem')[criterion]


def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode',choices=(*inputs.MODES,'all'),default='generic')
    cli.add_argument('--seeds',nargs='+',type=int,choices=inputs.SEEDS,default=inputs.SEEDS)
    cli.add_argument('--sources',nargs='+',choices=tuple(base.SOURCES),default=tuple(base.SOURCES))
    cli.add_argument('--augmentation',choices=('off','on','both'),default='both')
    cli.add_argument('--representations',nargs='+',choices=tuple(REPS),default=tuple(REPS))
    cli.add_argument('--metrics',nargs='+',choices=tuple(METRICS),default=tuple(METRICS))
    cli.add_argument('--datasets',nargs='+',choices=tuple(base.DATASETS),default=tuple(base.DATASETS))
    for name,path in (
        ('manifest','experiments/v01/boccia_v01_split_seed42.csv'),
        ('runs-dir','runs/experiment_v01'),
        ('data-root','data/processed/experiment_v01_seed42'),
        ('validation-audit-dir','runs/confidence_audit_v01'),
        ('independent-audit-dir','runs/confidence_audit_independent_v01_greedy'),
        ('test-summary','runs/evaluation_cpu_v01/summary_tests_cpu.csv'),
        ('original-root','.'),
        ('output','runs/extended_analysis_v01'),
    ):
        cli.add_argument(f'--{name}',type=Path,default=inputs.ROOT/path)
    for name in ('analysis-dir','dataset-analysis-dir','prediction-audit-dir'):
        cli.add_argument(f'--{name}',type=Path)
    cli.add_argument('--gap-validation-csv',type=Path,help='Auditoria CPU complementar, usada exclusivamente nos gaps da Representação 05.')
    cli.add_argument('--qualitative-selection',type=Path,help='Reutiliza imagens, variantes, modelos e hashes do CSV aprovado.')
    cli.add_argument('--formats',nargs='+',choices=('png','pdf','svg'),default=('png','pdf','svg'))
    cli.add_argument('--dpi',type=int,default=300)
    cli.add_argument('--grid-size',type=int,default=20)
    cli.add_argument('--min-support',type=int,default=5)
    cli.add_argument('--min-density-images',type=int,default=3)
    cli.add_argument('--tie-tolerance',type=float,default=1e-8)
    cli.add_argument('--qualitative-seeds',nargs='+',type=int,choices=inputs.SEEDS,default=[42])
    cli.add_argument('--selection-seed',type=int,default=42)
    cli.add_argument('--models',nargs='+',default=[])
    cli.add_argument('--images',nargs='+',default=[])
    cli.add_argument('--examples',type=int,default=2)
    cli.add_argument('--criteria',nargs='+',choices=CRITERIA,default=CRITERIA)
    cli.add_argument('--best-validation',action='store_true',help='Seleciona pelo maior mAP50–95 registrado na validação.')
    cli.add_argument('--allow-partial',action='store_true')
    cli.add_argument('--dry-run',action='store_true')
    cli.add_argument('--pilot',action='store_true',help='Gera uma figura piloto de cada representação ativa.')
    cli.add_argument('--revision-pilot',action='store_true',help='Gera as amostras visuais da Revisão 02, sem inferência.')
    return cli


def arguments(argv):
    p=parser()
    args=p.parse_args(argv)
    if (min(args.dpi,args.min_support,args.min_density_images,args.examples)<1 or not 2<=args.grid_size<=100
        or args.selection_seed<0 or not np.isfinite(args.tie_tolerance) or args.tie_tolerance<0):
        p.error('Parâmetros numéricos inválidos')
    for attr,order in [('seeds',inputs.SEEDS),('sources',base.SOURCES),('datasets',base.DATASETS),
                       ('representations',REPS),('metrics',METRICS),('criteria',CRITERIA)]:
        values=getattr(args,attr)
        if len(values)!=len(set(values)):
            p.error(f'Seleção duplicada: {attr}')
        setattr(args,attr,tuple(key for key in order if key in values))
    if args.revision_pilot:
        args.pilot=True
        args.mode='generic'
    if args.pilot and not args.revision_pilot:
        args.metrics=('map50_95',)
    for name,path in vars(args).items():
        if isinstance(path,Path):
            setattr(args,name,path.resolve())
    return args


def save_tables(directory, tables):
    for name, frame in tables.items():
        frame.to_csv(directory/f'{name}.csv',index=False,float_format='%.9g')


def readme(path,args):
    path.write_text(
        '# Boccia Vision — Representações 04 a 07\n\n'
        'Ponto de entrada único. A leitura e a validação de procedência reutilizam os geradores anteriores. '
        'Os testes aceitam somente auditorias corrigidas publicadas com marcador de conclusão.\n\n'
        '## 04 · Augmentation\n'
        'ON − OFF com mesma taxonomia, origem, seed, dataset e parâmetros de treino compatíveis. '
        f'Empates usam |Δ| ≤ {args.tie_tolerance:g}, nas unidades do gráfico. '
        'd_z é média das diferenças dividida pelo DP amostral; indisponível quando DP é nulo ou há menos de dois pares. '
        'Indicadores de custo são descritos como aumento, empate ou redução. As origens são analisadas separadamente.\n\n'
        '## 05 · Generalização\n'
        'Perfis usam mAP de validação da melhor época e mAP de teste do baseline corrigido, com procedência distinta. '
        'Gaps exigem o mesmo checkpoint e configuração, inclusive dispositivo. Quando compatível, o mAP da '
        'validação vem do baseline da própria auditoria, preservando o checkpoint avaliado. '
        'Os gaps são descritivos e a validação é mista Real/Synthetic. Os limiares de teste permanecem '
        'escolhidos na validação. A tabela gap_device_evidence.csv registra os dispositivos e os artefatos. '
        'Para completar o recorte Generic v01, execute futuramente em CPU apenas a validação dos 18 checkpoints '
        'auditados em GPU, com os mesmos pesos, split, resolução, batch, precisão, pós-processamento e baseline '
        'do teste corrigido. Calcule as métricas operacionais no limiar já congelado em cada teste '
        '(um valor por modelo, sem reotimização). Verifique hashes, protocolo e fingerprints, publique a '
        'validação complementar em pasta separada e use --gap-validation-csv exclusivamente nos gaps. '
        'O Test Blue investiga mudança de aparência com limitação de independência espacial. '
        'Faixas de densidade somam TP, FP, FN por modelo antes de calcular as métricas. '
        'Mapas de recall dividem TP por GT; exposições de modelos repetem GTs. '
        'A célula fundo × fundo fica fora da análise.\n\n'
        '## 06 · Localização\n'
        'ΔX/ΔY = centro previsto menos centro GT, em pixels originais, X para a direita e Y para baixo. '
        'Erro euclidiano = hypot(ΔX, ΔY). Os denominadores de normalização são a diagonal da imagem e '
        'sqrt(largura_GT × altura_GT), ambos em pixels originais. IoU vem do pareamento nativo na entrada. '
        'As faixas usam a dimensão equivalente GT reagrupada em 960; o recall inclui GTs sem detecção. '
        'Com cantos disponíveis, erros de dimensão são absolutos, seus relativos dividem pela dimensão GT, '
        'razão de áreas = área prevista/área GT e erro relativo = |razão − 1|. '
        'São fornecidas estatísticas por instância TP e por média das observações de cada imagem com TP. '
        'Compare o erro condicionado aos TPs junto com a cobertura de detecção.\n\n'
        '## 07 · Qualitativa\n'
        'A seed qualitativa padrão é 42. Amostragem aleatória usa seed fixa e o mesmo quadro para os modelos. '
        'Seleções dirigidas constam no manifesto. Caixa GT pareada e centro previsto são observáveis mesmo '
        'quando faltam cantos da previsão. FPs sem coordenadas aparecem apenas como contagens. A sobreposição '
        'de caixas é um critério geométrico de seleção. Oclusão física requer verificação visual ou metadados. '
        'A opção de exportação da auditoria é separada e requer autorização explícita para executar inferência.\n\n'
        'DP é amostral (ddof=1), quartis utilizam interpolação linear e suporte ausente fica em branco. '
        'As tabelas por imagem e por objeto preservam identificadores para auditoria. '
        'Percentuais de performance nas tabelas de representação valem 0–100. Campos operacionais e de recall '
        'nos detalhes permanecem em fração; Δ de métricas percentuais usa pp.\n',
        encoding='utf-8')


def main(argv=None):
    args=arguments(argv)
    inputs.sha.cache_clear()
    cards=inputs.scan_cards(args,allow_epoch_gaps=True,include_assets=False)
    conflicts=[dict(**identity(card,''),part='conflito',reason=reason) for card in cards for reason in card.conflicts]
    check(set(args.models)<=set(card.name for card in cards), 'Modelo qualitativo não pertence à seleção')
    if conflicts:
        for issue in conflicts[:15]:
            print(f'CONFLITO {issue["run"]}: {issue["reason"]}')
        return 1
    gap_validation,gap_files=load_gap_validation(args,cards)
    data,coverage,issues,files,manifest,board=collect(args,cards,gap_validation)
    files.update(gap_files)
    device_evidence=gap_device_evidence(cards,args) if '05' in args.representations else pd.DataFrame()
    frame=pd.DataFrame(base.observations(cards))
    files.update(verified_previous(args,frame,inputs.sha(args.manifest),manifest))
    frame=frame[frame.metric.isin(args.metrics) & frame.evaluation.isin((*args.datasets,'training'))].copy()
    performance=frame[frame.metric.isin(base.PERFORMANCE)].copy()
    summary=base.summarize(performance,args) if len(performance) else pd.DataFrame()
    off_on=paired(frame,cards,args.tie_tolerance) if '04' in args.representations else pd.DataFrame()
    pair_stats=summarize_pairs(off_on) if len(off_on) else pd.DataFrame()
    if '04' in args.representations and len(off_on):
        issues.extend(dict(mode=r.mode,source=r.source,seed=r.seed,evaluation=r.evaluation,
                           part='par ON/OFF',reason=r.reason,metric=r.metric) for r in off_on[off_on.delta.isna()].itertuples())
    if args.images:
        check(set(args.images)<=set().union(*(set(m) for m in manifest.values())),
              'Identificador de imagem não existe no manifesto')
    gaps=data['gaps']
    if len(gaps):
        print('Gaps comparáveis:',int(gaps.gap_pp.notna().sum()),'de',len(gaps))
    if len(device_evidence):
        print('Dispositivo por modelo/teste:',device_evidence.device_evidence.value_counts().to_dict())
    for (mode,scope), cohort in coverage.groupby(['mode','evaluation'],sort=False):
        print(f'{mode} / {scope}: auditorias {cohort.audit.sum()}/{len(cohort)}; detalhes {cohort.details.sum()}; '
              f'pares {cohort.matches.sum()}; previsões completas {cohort.full_predictions.sum()}')
    for issue in issues[:15]:
        print(f'{issue["part"].upper()} {issue.get("run","")} {issue["evaluation"]}: {issue["reason"]}')
    print('Saídas previstas: '+str(args.output)+'/<geração> · '+', '.join(REPS[r] for r in args.representations))
    if any(r['part']=='conflito' for r in issues) or (issues and not args.allow_partial):
        return 1
    if args.dry_run:
        print('Dry-run concluído. Nenhuma figura ou inferência executada.')
        return 0
    unavailable = list(issues)
    if '05' in args.representations and len(gaps):
        unavailable.extend(dict(**{key:getattr(row,key) for key in META}, metric=row.metric, part='gap', reason=row.reason)
                           for row in gaps[gaps.gap_pp.isna()].itertuples())
    if any(rep in args.representations for rep in ('06','07')):
        unavailable.extend(dict(**{key:getattr(row,key) for key in META},part='caixas previstas',
                                reason='Cantos das previsões e coordenadas dos FPs não foram exportados')
                           for row in coverage[coverage.matches & ~coverage.full_predictions].itertuples())
    target=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target.mkdir(parents=True,exist_ok=False)
    print(f'Geração: {target}',flush=True)
    figures=[]
    try:
        for mode in args_mode(args):
            root=target/mode
            for child in ('tables','presentation',*(REPS[r] for r in args.representations)):
                (root/child).mkdir(parents=True)
            subset=lambda data: data[data['mode'].eq(mode)] if 'mode' in data else data
            view={key:subset(value) for key,value in data.items()}
            writer=ReviewFigures(target,args,mode)
            if '04' in args.representations and len(off_on):
                augmentation_plots(writer,subset(off_on),subset(pair_stats),args)
            if '05' in args.representations:
                if len(summary):
                    generalization_plots(writer,subset(performance),subset(summary),view,args)
                elif not args.pilot:
                    for scope in args.datasets:
                        detail_plot(writer,view,scope,args)
            if '06' in args.representations:
                localization_plots(writer,view,args)
            selection = (qualitative_plots(writer,board,[c for c in cards if c.mode==mode],manifest,args,files,target)
                         if '07' in args.representations else pd.DataFrame())
            groups=['mode','source','augmentation','evaluation']
            density=view['density']
            if len(density):
                density=density.assign(support=density.images.ge(args.min_density_images))
            eligible=density.copy()
            if len(eligible):
                eligible.loc[~eligible.support,[*SCORES,'fp_per_image']] = np.nan
            size=view['sizes']
            localization=view['localization']
            errors=errors_by_model(view['image'])
            derived=dict(
                density_performance_summary=aggregate_models(eligible,[*groups,'density'],[*SCORES,'fp_per_image'],support='images'),
                size_performance_summary=aggregate_models(size,[*groups,'size'],['recall','iou_mean','center_px_mean',
                                                 'center_bbox_mean'],support='gt'),
                localization_across_seeds=aggregate_models(localization,[*groups,'metric','weighting'],
                                                             ['mean','median','rmse']),
                detection_errors_by_model=errors,
                detection_errors_across_seeds=aggregate_models(errors,groups,
                    ['fp_per_image','fn_per_image','missed_gt','incorrect_predictions']),
                gap_device_evidence=subset(device_evidence),
                spatial_recall_by_configuration=spatial_configurations(view['spatial'],args.min_support),
            )
            if len(view['matches']):
                loc_grid=[loc_cells(group,args.grid_size,args.min_support).assign(evaluation=scope)
                          for scope,group in view['matches'].groupby('evaluation',sort=False)]
                derived['localization_spatial_cells']=pd.concat(loc_grid)
            save_tables(root/'tables',dict(
                normalized_results=subset(frame), paired_augmentation_by_seed=subset(off_on),
                paired_augmentation_summary=subset(pair_stats), generalization_summary=subset(summary),
                generalization_gaps=view['gaps'], density_performance=density, confidence_sensitivity=view['confidence'],
                localization_summary=localization, localization_pairs=view['matches'], size_performance=size,
                qualitative_selection=selection, spatial_recall_cells=view['spatial'], per_image=view['image'],
                gt_detection=view['objects'], **derived,
            ))
            figures.extend(writer.index)
        inputs.out_json(target/'generation_config.json',dict(arguments=vars(args),matching_algorithm=inputs.MATCHING,
                     numpy=np.__version__,pandas=pd.__version__,matplotlib=base.matplotlib.__version__,
                     python=sys.version,sd_ddof=1,quartiles='linear'))
        # The shared provenance helper records the hash of each audited table and checkpoint.
        provenance=base.provenance(cards)
        provenance['file_sha256'].update(files)
        inputs.out_json(target/'data_provenance.json',provenance)
        save_tables(target,dict(coverage=coverage,missing_results=pd.DataFrame(unavailable,columns=[*META,'metric','part','reason']),
                                figure_index=pd.DataFrame(figures)))
        readme(target/'README.md',args)
    except (OSError,ValueError,RuntimeError) as exc:
        inputs.out_json(target/'errors.json',[{'error':str(exc)}])
        raise
    inputs.out_json(target/'errors.json',[])
    print(f'{len(figures)} arquivos de figura indexados.')
    return 0


def args_mode(args):
    return [mode for mode in inputs.MODES if args.mode in (mode,'all')]


if __name__=='__main__':
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit(f'ERRO: {exc}')
