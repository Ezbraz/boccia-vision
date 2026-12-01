"""Boccia Vision v01: train/evaluate fixed splits. Run from repository root.
Default is a read-only plan; pass --run to execute. One GPU job at a time.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

MODES = ('generic', 'color')
SOURCES = ('real', 'synthetic', 'hybrid')
SEEDS = (13, 18, 42, 123, 2026)
TESTS = ('test_real', 'test_p1p2', 'test_synthetic', 'test_blue')
OFF = dict.fromkeys(('hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear',
                     'perspective','flipud','fliplr','bgr','mosaic','mixup','cutmix','copy_paste'), 0.0)
ON = {**OFF, 'hsv_s': .15, 'hsv_v': .25, 'degrees': 5., 'translate': .05,
      'scale': .15, 'fliplr': .5}
BASE = dict(epochs=120, patience=20, imgsz=960, batch=2, device=0, amp=False,
            workers=0, cache=False, optimizer='AdamW', lr0=.001, lrf=.01,
            weight_decay=.0005, warmup_epochs=3., deterministic=True,
            multi_scale=0., pretrained=True, close_mosaic=0, val=True,
            save=True, save_period=-1, plots=True, augment=False, rect=False,
            fraction=1.0, cos_lr=False)
EXPECTED_ULTRALYTICS = '8.4.216'
EXPECTED_TORCH = '2.15.0+cu132'

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def make_jobs(args):
    modes = MODES if args.mode == 'all' else (args.mode,)
    aug = ('off','on') if args.augmentation == 'both' else (args.augmentation,)
    return [(m, s, a, seed) for m in modes for seed in args.seeds for a in aug for s in SOURCES if s in args.sources]

def job_name(job):
    m,s,a,seed = job
    return f'{m}_{s}_aug_{a}_seed{seed}'

def read_results(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [{k.strip(): v.strip() for k,v in row.items()} for row in csv.DictReader(f)]

def finite(value):
    n = float(value)
    require(math.isfinite(n), f'Non-finite metric: {value}')
    return n

def validate_results(path):
    rows = read_results(path)
    require(rows, f'No epochs recorded in {path}')
    for row in rows:
        for k,v in row.items():
            if k.startswith(('train/','val/','metrics/')):
                finite(v)
    return rows

def write_csv(path, rows, fields):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def refresh_summaries(out):
    validation, tests = [], []
    for job in sorted(out.glob('*/completed.json')):
        d = job.parent
        meta = read_json(d/'job.json')
        info = {k:meta[k] for k in ('mode','source','augmentation','seed')}
        rows = validate_results(d/'results.csv')
        peak = max(rows, key=lambda r:finite(r['metrics/mAP50-95(B)']))
        validation.append({**info, 'epochs_completed':len(rows), 'peak_val_epoch':peak['epoch'],
            'precision_at_peak':peak['metrics/precision(B)'], 'recall_at_peak':peak['metrics/recall(B)'],
            'map50_at_peak':peak['metrics/mAP50(B)'], 'map50_95_peak':peak['metrics/mAP50-95(B)'],
            'last_map50_95':rows[-1]['metrics/mAP50-95(B)'], 'time_csv_last_seconds':rows[-1].get('time',''),
            'best_weights':str(d/'weights/best.pt')})
        for p in sorted((d/'evaluation').glob('*/metrics.json')):
            data = read_json(p)
            require(data['weights_sha256']==sha(d/'weights/best.pt'), f'Stale test results: {p}')
            tests.append({**info,'test':p.parent.name,**data['metrics']})
    base = ['mode','source','augmentation','seed']
    write_csv(out/'summary_validation.csv',validation,base+['epochs_completed','peak_val_epoch','precision_at_peak',
        'recall_at_peak','map50_at_peak','map50_95_peak','last_map50_95','time_csv_last_seconds','best_weights'])
    keys = sorted({k for r in tests for k in r if k not in base+['test']})
    write_csv(out/'summary_tests.csv',tests,base+['test']+keys)

# The worker runs in a fresh interpreter, avoiding GPU state leaking across runs.
def worker(meta_path, action, test=None):
    meta = read_json(meta_path)
    import torch
    import ultralytics
    from ultralytics import YOLO
    require(ultralytics.__version__ == EXPECTED_ULTRALYTICS, f'Unexpected Ultralytics version: {ultralytics.__version__}')
    require(torch.__version__ == EXPECTED_TORCH, f'Unexpected PyTorch version: {torch.__version__}')
    require(torch.cuda.is_available(), 'CUDA unavailable; use the project .venv')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    d = meta_path.parent
    if action in ('train','resume'):
        if action == 'resume':
            # Same dataset and saved hyperparameters; custom Albumentations policy explicit again.
            model = YOLO(str(d/'weights/last.pt'))
            model.train(resume=True, augmentations=[])
        else:
            model = YOLO(meta['weights'])
            model.train(**meta['train_args'], augmentations=[])
        require(Path(model.trainer.save_dir).resolve() == d.resolve(), 'Unexpected training output directory')
        rows = validate_results(d/'results.csv')
        require((d/'weights/best.pt').is_file() and (d/'weights/last.pt').is_file(), 'Missing weights')
        write_json(d/'completed.json', {'epochs_completed':len(rows),'last_epoch':rows[-1]['epoch']})
    else:
        require(test in TESTS, 'Invalid test')
        e = d/'evaluation'/test
        model = YOLO(str(d/'weights/best.pt'))
        metrics = model.val(data=str(Path(meta['train_args']['data']).parent/(test+'.yaml')),
             split='test', imgsz=960, batch=2, device=0, workers=0, half=False,
             augment=False, plots=True, project=str(e.parent), name=e.name, exist_ok=True)
        result = {str(k):finite(v) for k,v in metrics.results_dict.items()}
        write_json(e/'metrics.json', {'weights_sha256':sha(d/'weights/best.pt'),'metrics':result})

def launch(meta_path, action, log, test=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(meta_path), action]
    if test:
        command.append(test)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    with log.open('a', encoding='utf-8') as f:
        f.write(f'\n=== {action} {test or ""} ===\n'); f.flush()
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', env=env)
        try:
            for line in p.stdout:
                f.write(line); f.flush()
                print(line, end='', flush=True)
            code = p.wait()
        except KeyboardInterrupt:
            if p.poll() is None:
                # Ctrl+C is also delivered to the child on a normal Windows console.
                try: p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.terminate(); p.wait()
            raise
    require(code==0, f'Worker failed ({code}). See {log}')

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('generic','color','all'), default='all')
    p.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument('--augmentation', choices=('off','on','both'), default='both')
    p.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    p.add_argument('--stage', choices=('train','evaluate'), default='train')
    p.add_argument('--tests', nargs='+', choices=TESTS, default=list(TESTS))
    p.add_argument('--run', action='store_true', help='Execute; otherwise only display plan')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--resume', action='store_true', help='Resume interrupted runs from last.pt; never overwrite')
    group.add_argument('--restart-incomplete', action='store_true', help='Archive incomplete job and restart from initial weights')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--weights', type=Path, default=Path('yolo26s.pt'))
    return p

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv)>4 else None); return
    args=parser().parse_args()
    require(len(set(args.seeds))==len(args.seeds) and len(set(args.sources))==len(args.sources) and len(set(args.tests))==len(args.tests), 'Repeated selector')
    root=args.root.resolve(); os.chdir(root)
    data=root/'data/processed/experiment_v01_seed42'; out=root/'runs/experiment_v01'; weights=(root/args.weights).resolve()
    jobs=make_jobs(args)
    print(f'Stage: {args.stage}; {len(jobs)} selected jobs. Output: {out}')
    for job in jobs:
        d=out/job_name(job)
        status='completed' if (d/'completed.json').is_file() else 'incomplete' if d.exists() else 'pending'
        print(f'  {job_name(job):43} {status}')
    if not args.run:
        print('Plan only. Use --run to execute.'); return
    require((data/'split_manifest.csv').is_file() and (data/'protocol.json').is_file(), 'Dataset not materialized')
    manifest=sha(data/'split_manifest.csv')
    if args.stage=='train':
        require(weights.is_file(), f'Initial weights not found: {weights}. Use --weights PATH to the original yolo26s.pt from the pilot.')
        initial_sha=sha(weights)
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive lock: prevents accidental concurrent runs from this script.
    lock=out/'.active.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Lock exists: {lock}. Check that no script or worker is running before removing a stale lock.')
    with os.fdopen(fd,'w') as f: f.write(str(os.getpid()))
    try:
        refresh_summaries(out)
        for job in jobs:
            m,s,a,seed=job; d=out/job_name(job); meta_path=d/'job.json'
            if args.stage=='evaluate':
                if not (d/'completed.json').is_file():
                    print('Skip (training incomplete):', d.name); continue
                meta=read_json(meta_path)
                require(meta['manifest_sha256']==manifest, 'Dataset manifest changed')
                for test in args.tests:
                    p=d/'evaluation'/test/'metrics.json'
                    if p.is_file():
                        require(read_json(p)['weights_sha256']==sha(d/'weights/best.pt'), 'Test weights changed')
                        print('Skip completed test:', d.name, test); continue
                    require((data/m/s/(test+'.yaml')).is_file(), f'Missing {test}.yaml')
                    launch(meta_path,'evaluate',d/'logs'/f'{test}.log',test)
                    refresh_summaries(out)
                continue
            yaml=data/m/s/'data.yaml'; require(yaml.is_file(), f'Missing {yaml}')
            meta={'mode':m,'source':s,'augmentation':a,'seed':seed,'manifest_sha256':manifest,
                  'weights':str(weights),'initial_weights_sha256':initial_sha,
                  'ultralytics':EXPECTED_ULTRALYTICS,'torch':EXPECTED_TORCH,'albumentations_custom':[],
                  'train_args':{**BASE,**(ON if a=='on' else OFF),'seed':seed,'data':str(yaml),
                                'project':str(out),'name':d.name,'exist_ok':True}}
            if (d/'completed.json').is_file():
                require(read_json(meta_path)==meta, f'Completed job config changed: {d}')
                print('Skip completed:',d.name); continue
            action='train'
            if d.exists():
                if args.restart_incomplete:
                    archive=out/'_archived'/f'{d.name}_{uuid.uuid4().hex[:8]}'
                    archive.parent.mkdir(exist_ok=True); shutil.move(str(d),str(archive)); print('Archived:',archive)
                elif args.resume:
                    require(meta_path.is_file() and read_json(meta_path)==meta, f'Cannot resume: config mismatch {d}')
                    require((d/'weights/last.pt').is_file(), f'No last.pt in {d}; use --restart-incomplete to archive and restart')
                    action='resume'
                else:
                    raise RuntimeError(f'Incomplete job {d.name}. Use --resume or --restart-incomplete.')
            d.mkdir(exist_ok=True)
            if action=='train': write_json(meta_path,meta)
            launch(meta_path,action,d/'logs/train.log')
            refresh_summaries(out)
        print('Finished selected jobs. Summaries:',out)
    finally:
        lock.unlink(missing_ok=True)

if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed runs remain saved. Resume using --resume.',file=sys.stderr); sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr); sys.exit(1)
