"""Boccia Vision v01: independent CPU evaluation of completed runs.
Default: dry run, Generic seed 42, both augmentation policies, real tests.
Use --run to execute. Does not edit training runs or the original datasets.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

MODES = ('generic', 'color')
SOURCES = ('real', 'synthetic', 'hybrid')
SEEDS = (13, 18, 42, 123, 2026)
COUNTS = {'test_real': 123, 'test_p1p2': 113, 'test_synthetic': 49, 'test_blue': 60}
NAMES = {'generic': {0: 'ball'}, 'color': {0: 'blue_ball', 1: 'red_ball', 2: 'white_ball'}}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--mode', choices=(*MODES, 'all'), default='generic')
    p.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=[42])
    p.add_argument('--augmentation', choices=('off', 'on', 'both'), default='both')
    p.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    p.add_argument('--tests', nargs='+', choices=tuple(COUNTS), default=['test_real', 'test_p1p2'])
    p.add_argument('--threads', type=int, default=2, help='CPU thread limit (default 2)')
    p.add_argument('--run', action='store_true', help='Execute; otherwise dry run')
    return p


def jobs(args):
    modes = MODES if args.mode == 'all' else (args.mode,)
    augs = ('off', 'on') if args.augmentation == 'both' else (args.augmentation,)
    return [(m, s, a, seed) for m in modes for seed in args.seeds for a in augs
            for s in SOURCES if s in args.sources]


def name(job):
    m, s, a, seed = job
    return f'{m}_{s}_aug_{a}_seed{seed}'


def load_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    result = {}
    for test, n in COUNTS.items():
        selected = [r for r in rows if r['role'] == test]
        require(len(selected) == n, f'{test}: expected {n} manifest images, got {len(selected)}')
        require(len({r['output_name'] for r in selected}) == n, f'Duplicate names in {test}')
        if test in ('test_real', 'test_p1p2'):
            require(all(r['domain'] == 'real' for r in selected), f'Non-real image in {test}')
        else:
            require(all(r['domain'] == 'synthetic' for r in selected), f'Non-synthetic image in {test}')
        result[test] = sorted(selected, key=lambda r: r['output_name'])
    return result


def check_run(run, job, manifest_hash):
    meta = read_json(run / 'job.json')
    require(tuple(meta[k] for k in ('mode', 'source', 'augmentation', 'seed')) == job,
            f'Run metadata mismatch: {run.name}')
    require(meta['manifest_sha256'] == manifest_hash, f'Manifest changed: {run.name}')
    complete = read_json(run / 'completed.json')
    require(int(complete['epochs_completed']) > 0, f'Invalid completed marker: {run.name}')
    require((run / 'weights/best.pt').is_file(), f'best.pt missing: {run.name}')
    return meta, complete


def verify_test(base, test, rows, mode, *, yaml_name=None):
    """Validate materialized test files and fingerprint images AND labels."""
    idir, ldir = base / 'images' / test, base / 'labels' / test
    yaml_path = base / (yaml_name or test + '.yaml')
    require(yaml_path.is_file(), f'Missing evaluation YAML: {yaml_path}')
    require(idir.is_dir() and ldir.is_dir(), f'Missing test directories: {base} / {test}')
    expected = {r['output_name'] for r in rows}
    actual = {p.name for p in idir.iterdir() if p.is_file() and p.suffix.lower() in
              {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}}
    require(actual == expected, f'Test image list mismatch: {idir}')
    require({p.name for p in ldir.glob('*.txt')} == {Path(n).stem + '.txt' for n in expected},
            f'Test label list mismatch: {ldir}')
    fingerprint = hashlib.sha256()
    files = []
    for r in rows:
        image = idir / r['output_name']
        label = ldir / (image.stem + '.txt')
        image_sha = sha(image)
        require(image_sha == r['file_sha256'], f'Image changed since audit: {image}')
        content = label.read_bytes()
        lines = [line.split() for line in content.decode('utf-8-sig').splitlines() if line.strip()]
        require(len(lines) == int(r['annotations']), f'Annotation count mismatch: {label}')
        for line in lines:
            require(len(line) == 5 and line[0] in {str(k) for k in NAMES[mode]}, f'Invalid label: {label}')
            vals = list(map(float, line[1:]))
            require(all(math.isfinite(v) and 0 <= v <= 1 for v in vals) and min(vals[2:]) > 0,
                    f'Invalid bounding box: {label}')
        label_sha = hashlib.sha256(content).hexdigest()
        fingerprint.update(f'{image.name}\t{image_sha}\t{label_sha}\n'.encode())
        files.append((image, label, image_sha, label_sha))
    return fingerprint.hexdigest(), files


def refresh_summary(out):
    rows = []
    for path in sorted(out.glob('*/*/metrics.json')):
        data = read_json(path)
        rows.append({**{k: data[k] for k in ('run', 'mode', 'source', 'augmentation', 'seed', 'test',
                                            'images', 'epochs_completed', 'epochs_max', 'device', 'threads',
                                            'weights_sha256', 'manifest_sha256', 'test_sha256', 'elapsed_seconds')},
                     **data['metrics']})
    base = ['run', 'mode', 'source', 'augmentation', 'seed', 'test', 'images', 'epochs_completed',
            'epochs_max', 'device', 'threads', 'metrics/precision(B)', 'metrics/recall(B)',
            'metrics/mAP50(B)', 'metrics/mAP50-95(B)', 'fitness', 'elapsed_seconds',
            'weights_sha256', 'manifest_sha256', 'test_sha256']
    extra = sorted({k for row in rows for k in row} - set(base))
    tmp = out / 'summary_tests_cpu.csv.tmp'
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=base + extra)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / 'summary_tests_cpu.csv')


def evaluate_one(YOLO, out, run, job, test, meta, complete, fingerprint, files, manifest_hash, args):
    m, s, a, seed = job
    target = out / run.name / test
    result_path = target / 'metrics.json'
    weights = run / 'weights/best.pt'
    weights_hash = sha(weights)
    settings = dict(split='test', imgsz=960, batch=2, device='cpu', workers=0, half=False,
                    augment=False, plots=True)
    provenance = dict(run=run.name, mode=m, source=s, augmentation=a, seed=seed, test=test,
                      images=len(files), epochs_completed=int(complete['epochs_completed']),
                      epochs_max=int(meta['train_args']['epochs']), device='cpu', threads=args.threads,
                      weights_sha256=weights_hash, manifest_sha256=manifest_hash, test_sha256=fingerprint,
                      ultralytics=meta['ultralytics'], torch=meta['torch'], val_args=settings)
    if result_path.is_file():
        prior = read_json(result_path)
        require(all(prior.get(k) == v for k, v in provenance.items()),
                f'Existing result differs in provenance/settings: {result_path}. Archive it manually first.')
        print(f'SKIP evaluated: {run.name} / {test}', flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    print(f'EVALUATE: {run.name} / {test} ({len(files)} images)', flush=True)
    started = time.monotonic()
    # Real copies (not hard links): Ultralytics may create caches or repair JPEGs.
    # All writes, including validation caches, stay outside the training datasets.
    with tempfile.TemporaryDirectory(prefix='boccia_cpu_', dir=out) as tmp:
        stage = Path(tmp)
        (stage / 'images/test').mkdir(parents=True)
        (stage / 'labels/test').mkdir(parents=True)
        for image, label, image_sha, label_sha in files:
            dst_i = stage / 'images/test' / image.name
            dst_l = stage / 'labels/test' / label.name
            shutil.copy2(image, dst_i)
            shutil.copy2(label, dst_l)
            require(sha(dst_i) == image_sha and sha(dst_l) == label_sha,
                    f'Test files changed during copy: {image.name}')
        local_weights = stage / 'best.pt'
        shutil.copy2(weights, local_weights)
        require(sha(local_weights) == weights_hash, f'Weights changed during copy: {run.name}')
        # Ultralytics expects train/val keys even when split=test. They point to
        # the isolated test folder solely for schema compatibility; no train() call.
        yaml = stage / 'data.yaml'
        names = ', '.join(f'{k}: {v}' for k, v in NAMES[m].items())
        yaml.write_text('path: ' + json.dumps(stage.as_posix(), ensure_ascii=False) + '\n'
                        'train: images/test\nval: images/test\ntest: images/test\n'
                        'names: {' + names + '}\n', encoding='utf-8')
        model = YOLO(str(local_weights))
        metrics = model.val(data=str(yaml), **settings, project=str(target.parent), name=target.name,
                            exist_ok=True)
        result = {str(k): float(v) for k, v in metrics.results_dict.items()}
        require(all(math.isfinite(v) for v in result.values()), 'Non-finite evaluation metrics')
        for k in ('metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)'):
            require(k in result, f'Missing metric: {k}')
        del model, metrics
        gc.collect()
    require(sha(weights) == weights_hash, f'Original best.pt changed: {run.name}')
    write_json(result_path, {**provenance, 'elapsed_seconds': round(time.monotonic() - started, 3),
                             'metrics': result})
    refresh_summary(out)
    print(f'DONE: {run.name} / {test}: {result}', flush=True)


def main():
    args = parser().parse_args()
    require(args.threads >= 1, '--threads must be positive')
    for values in (args.seeds, args.sources, args.tests):
        require(len(values) == len(set(values)), 'Repeated selector')
    root = args.root.resolve()
    data = root / 'data/processed/experiment_v01_seed42'
    runs = root / 'runs/experiment_v01'
    out = root / 'runs/evaluation_cpu_v01'
    selected = []
    for job in jobs(args):
        run = runs / name(job)
        if not (run / 'completed.json').is_file():
            print(f'SKIP incomplete/pending: {run.name}')
            continue
        if not (run / 'weights/best.pt').is_file() or not (run / 'job.json').is_file():
            print(f'SKIP missing job.json or best.pt: {run.name}')
            continue
        selected.append((run, job))
        print(f'READY: {run.name}')
    print(f'{len(selected)} completed models; {len(selected) * len(args.tests)} selected evaluations (including cached).')
    print(f'Tests: {", ".join(args.tests)}; CPU threads: {args.threads}; Output: {out}')
    if not args.run:
        print('Dry run only. No files changed. Add --run to evaluate.'); return
    require(selected, 'No completed models available')
    manifest = data / 'split_manifest.csv'
    manifest_hash = sha(manifest)
    rows_by_test = load_manifest(manifest)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / '.cpu_evaluation.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'CPU evaluator lock exists: {lock}. Check for a running evaluator; do not remove an active lock.')
    with os.fdopen(fd, 'w') as f:
        f.write(str(os.getpid()))
    try:
        # Set BEFORE importing numerical libraries. Never expose CUDA to this process.
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[var] = str(args.threads)
        config = out / '_ultralytics_config'
        config.mkdir(exist_ok=True)
        os.environ['YOLO_CONFIG_DIR'] = str(config)
        import torch
        import cv2
        import ultralytics
        from ultralytics import YOLO
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        require(not torch.cuda.is_available(), 'CUDA still visible; stopping to protect GPU training')
        print(f'CPU only; torch={torch.__version__}; ultralytics={ultralytics.__version__}', flush=True)
        checked = {}
        refresh_summary(out)
        for run, job in selected:
            meta, complete = check_run(run, job, manifest_hash)
            require(meta['ultralytics'] == ultralytics.__version__, f'Ultralytics mismatch: {run.name}')
            require(meta['torch'] == torch.__version__, f'PyTorch mismatch: {run.name}')
            require(int(meta['train_args']['imgsz']) == 960 and int(meta['train_args']['batch']) == 2,
                    f'Unexpected training protocol: {run.name}')
            for test in args.tests:
                fingerprint, files = verify_test(data / job[0] / job[1], test, rows_by_test[test], job[0])
                key = (job[0], test)
                require(key not in checked or checked[key] == fingerprint,
                        f'Common test labels/images differ across sources: {key}')
                checked[key] = fingerprint
                evaluate_one(YOLO, out, run, job, test, meta, complete, fingerprint, files, manifest_hash, args)
        refresh_summary(out)
        print(f'Finished. Summary: {out / "summary_tests_cpu.csv"}', flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed CPU evaluations remain saved. Rerun the same command to continue.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
