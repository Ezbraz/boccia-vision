"""Boccia Vision V02: train/evaluate Generic Hybrid Full (914 training images). Run from repository root.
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

MODES = ('generic',)
SOURCES = ('hybrid_full',)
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
    validation, tests, tests_cpu = [], [], []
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
        for folder, device, target in [('evaluation', 'gpu', tests), ('evaluation_cpu', 'cpu', tests_cpu)]:
            for p in sorted((d/folder).glob('*/metrics.json')):
                data = read_json(p)
                require(data['weights_sha256']==sha(d/'weights/best.pt'), f'Stale test results: {p}')
                require(data.get('device', 'gpu')==device, f'Unexpected evaluation device: {p}')
                target.append({**info,'test':p.parent.name,**data['metrics']})
    base = ['mode','source','augmentation','seed']
    write_csv(out/'summary_validation.csv',validation,base+['epochs_completed','peak_val_epoch','precision_at_peak',
        'recall_at_peak','map50_at_peak','map50_95_peak','last_map50_95','time_csv_last_seconds','best_weights'])
    keys = sorted({k for r in tests for k in r if k not in base+['test']})
    write_csv(out/'summary_tests.csv',tests,base+['test']+keys)
    if tests_cpu:
        cpu_keys = sorted({k for r in tests_cpu for k in r if k not in base+['test']})
        write_csv(out/'summary_tests_cpu.csv',tests_cpu,base+['test']+cpu_keys)

# The worker runs in a fresh interpreter, avoiding GPU state leaking across runs.
def worker(meta_path, action, test=None, eval_device="gpu"):
    meta = read_json(meta_path)
    import torch
    import ultralytics
    from ultralytics import YOLO
    require(ultralytics.__version__ == EXPECTED_ULTRALYTICS, f'Unexpected Ultralytics version: {ultralytics.__version__}')
    require(torch.__version__ == EXPECTED_TORCH, f'Unexpected PyTorch version: {torch.__version__}')
    require(eval_device in ('gpu','cpu'), 'Invalid evaluation device')
    if action != 'evaluate' or eval_device == 'gpu':
        require(torch.cuda.is_available(), 'CUDA unavailable; use the project .venv')
        print('GPU:', torch.cuda.get_device_name(0), flush=True)
    else:
        print('Evaluation device: CPU (FP32)', flush=True)
    d = meta_path.parent
    require(sha(Path(meta['train_args']['data']))==meta['dataset_snapshot']['yaml_sha256']['data.yaml'], 'Training YAML changed')
    if action=='train':
        require(sha(Path(meta['weights']))==meta['initial_weights_sha256'], 'Initial weights changed')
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
        write_json(d/'completed.json', {'epochs_completed':len(rows),'last_epoch':rows[-1]['epoch'], 'best_weights_sha256':sha(d/'weights/best.pt')})
    else:
        require(test in TESTS, 'Invalid test')
        e = d/('evaluation_cpu' if eval_device=='cpu' else 'evaluation')/test
        require(sha(Path(meta['train_args']['data']).parent/(test+'.yaml'))==meta['dataset_snapshot']['yaml_sha256'][test+'.yaml'], 'Test YAML changed')
        require(read_json(d/'completed.json')['best_weights_sha256']==sha(d/'weights/best.pt'), 'Best weights changed')
        model = YOLO(str(d/'weights/best.pt'))
        metrics = model.val(data=str(Path(meta['train_args']['data']).parent/(test+'.yaml')),
             split='test', imgsz=960, batch=2, device='cpu' if eval_device=='cpu' else 0, workers=0, half=False,
             augment=False, plots=True, project=str(e.parent), name=e.name, exist_ok=True)
        result = {str(k):finite(v) for k,v in metrics.results_dict.items()}
        write_json(e/'metrics.json', {'weights_sha256':sha(d/'weights/best.pt'), 'device':eval_device, 'metrics':result})

def launch(meta_path, action, log, test=None, eval_device="gpu"):
    log.parent.mkdir(parents=True,exist_ok=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(meta_path), action]
    if test:
        command.extend([test, eval_device])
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


# V02 preflight reconstructs the approved plan rather than trusting only a mutable manifest.
def guard_dir(root, directory):
    current=root
    for part in directory.relative_to(root).parts:
        current=current/part
        require(not current.is_symlink() and not getattr(current,'is_junction',lambda:False)(), f'Redirected directory: {current}')
        require(current.resolve()==current and (not current.exists() or current.is_dir()), f'Invalid directory: {current}')


def historical_weights(root):
    digests=set()
    for source in ('real','synthetic','hybrid'):
        for seed in SEEDS:
            for aug in ('on','off'):
                job=root/'runs/experiment_v01'/f'generic_{source}_aug_{aug}_seed{seed}'
                meta=read_json(job/'job.json')
                require((job/'completed.json').is_file(), f'Historical job incomplete: {job}')
                h=meta['initial_weights_sha256']
                require(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h), f'Invalid historical weights hash: {job}')
                digests.add(h)
                expected={**BASE,**(ON if aug=='on' else OFF),'seed':seed}
                require(all(meta['train_args'].get(k)==v for k,v in expected.items()), f'Historical hyperparameters differ: {job}')
                require(meta['ultralytics']==EXPECTED_ULTRALYTICS and meta['torch']==EXPECTED_TORCH and meta['albumentations_custom']==[], f'Historical software configuration differs: {job}')
    require(len(digests)==1,'V01 did not use a single initial weights hash')
    return digests.pop()


def verify_dataset(root,data):
    import prepare_experiment_v02_full as prep
    from collections import Counter
    guard_dir(root,data)
    audit_rows,pairs=prep.read_audit(root/'data/processed/audit_v02',root/'experiments/v01/boccia_v01_split_seed42.csv')
    subprocess.run([sys.executable,str(root/'scripts/audit_v01_integrity.py'),'--root',str(root)],check=True)
    plan,archives=prep.make_plan(root,audit_rows)
    rows=prep.read_csv(data/'split_manifest.csv')
    expected=[{k:str(v) for k,v in r.items() if k!='label_bytes'} for r in plan]
    require(rows==expected,'V02 manifest differs from the approved preparation plan')
    digest=sha(data/'split_manifest.csv')
    protocol=read_json(data/'protocol.json')
    require(protocol['split_manifest_sha256']==digest and protocol['reference_manifest_sha256']==prep.REFERENCE_SHA and protocol['source_label_archive_sha256']==archives and protocol['counts']==prep.COUNTS and protocol['train_by_domain']=={'real':540,'synthetic':374} and protocol['mode']=='generic' and protocol['source']=='hybrid_full' and protocol['split_seed']==42,'Protocol mismatch')
    require(read_json(data/'review_decisions.json')==prep.DECISION,'Review decisions changed')
    decisions=prep.read_csv(data/'pair_review_decisions.csv')
    expected_pairs=[{**p,'decision':'retain_training_only' if p['review_policy']=='training_similarity_review' else 'retain_historical_blue_exception','notes':'Group-policy decision; not individual visual review.'} for p in pairs]
    require(decisions==expected_pairs,'Pair review decisions changed')
    base=data/'generic/hybrid_full'
    common='path: '+json.dumps(base.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\nnames: {0: ball}\n'
    yaml_hashes={}
    for name,test in [('data.yaml','test_real')]+[(t+'.yaml',t) for t in TESTS]:
        p=base/name
        require(p.read_text(encoding='utf-8')==common+'test: images/'+test+'\n',f'Unexpected YAML content: {p}')
        yaml_hashes[name]=sha(p)
    for split,count in prep.COUNTS.items():
        rr=[r for r in rows if r['split']==split]
        require(len(rr)==count,f'Unexpected manifest count: {split}')
        for kind in ('images','labels'):
            directory=base/kind/split
            guard_dir(root,directory)
            expected_names={r['output_name'] if kind=='images' else Path(r['output_name']).stem+'.txt' for r in rr}
            actual={p.name for p in directory.iterdir()}
            require(actual==expected_names,f'Missing/extra entries in {directory}: {sorted(actual^expected_names)[:8]}')
            for r in rr:
                name=r['output_name'] if kind=='images' else Path(r['output_name']).stem+'.txt'
                p=directory/name
                require(p.is_file() and not p.is_symlink() and sha(p)==r['image_sha256' if kind=='images' else 'label_sha256'],f'Changed dataset file: {p}')
    require(Counter(r['domain'] for r in rows if r['split']=='train')=={'real':540,'synthetic':374},'Training domain composition mismatch')
    return {'manifest_sha256':digest,'protocol_sha256':sha(data/'protocol.json'),'review_decisions_sha256':sha(data/'review_decisions.json'),'pair_review_sha256':sha(data/'pair_review_decisions.csv'),'yaml_sha256':yaml_hashes}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('generic',), default='generic')
    p.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[42])
    p.add_argument('--augmentation', choices=('off','on','both'), default='on')
    p.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    p.add_argument('--stage', choices=('train','evaluate'), default='train')
    p.add_argument('--tests', nargs='+', choices=TESTS, default=list(TESTS))
    p.add_argument('--eval-device', choices=('gpu','cpu'), default='gpu', help='Evaluation only; CPU results use evaluation_cpu and summary_tests_cpu.csv')
    action=p.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true', help='Execute after verified preflight')
    action.add_argument('--dry-run', action='store_true', help='Verify dataset and historical weights without training (default)')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--resume', action='store_true', help='Resume interrupted runs from last.pt; never overwrite')
    group.add_argument('--restart-incomplete', action='store_true', help='Archive incomplete job and restart from initial weights')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--weights', type=Path, default=Path('yolo26s.pt'))
    return p

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv)>4 else None, sys.argv[5] if len(sys.argv)>5 else 'gpu'); return
    args=parser().parse_args()
    require(args.stage=='evaluate' or args.eval_device=='gpu', '--eval-device cpu requires --stage evaluate')
    require(len(set(args.seeds))==len(args.seeds) and len(set(args.sources))==len(args.sources) and len(set(args.tests))==len(args.tests), 'Repeated selector')
    root=args.root.resolve(); os.chdir(root)
    data=root/'data/processed/experiment_v02_full_seed42'; out=root/'runs/experiment_v02_full'; weights=(root/args.weights).resolve()
    guard_dir(root, out)
    jobs=make_jobs(args)
    print(f'Stage: {args.stage}; {len(jobs)} selected jobs. Output: {out}')
    if args.stage=='evaluate': print('Evaluation device:',args.eval_device)
    for job in jobs:
        d=out/job_name(job)
        status='completed' if (d/'completed.json').is_file() else 'incomplete' if d.exists() else 'pending'
        print(f'  {job_name(job):43} {status}')
    snapshot=verify_dataset(root, data)
    manifest=snapshot['manifest_sha256']
    initial_sha=historical_weights(root)
    if args.stage=='train':
        require(weights.is_file(), f'Initial weights not found: {weights}. Use --weights PATH to original yolo26s.pt.')
        require(sha(weights)==initial_sha, 'Initial weights differ from the historical V01 runs')
    print('PASS: 1384 images and labels verified, including 914 train and 470 frozen holdout records.')
    print('Historical initial weights SHA-256:',initial_sha)
    if not args.run:
        print('DRY RUN OK: no training or evaluation executed; no data or reports written.'); return
    require(not (root/'runs/experiment_v01/.active.lock').exists(), 'V01 lock exists; do not run both trainers concurrently.')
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
                require(read_json(d/'completed.json')['best_weights_sha256']==sha(d/'weights/best.pt'), 'Best weights changed')
                require(meta['manifest_sha256']==manifest and meta.get('dataset_snapshot')==snapshot, 'Dataset snapshot changed')
                require(meta.get('initial_weights_sha256')==initial_sha and meta['train_args']['data']==str(data/m/s/'data.yaml'), 'Historical weights or dataset path mismatch')
                for test in args.tests:
                    folder='evaluation_cpu' if args.eval_device=='cpu' else 'evaluation'
                    p=d/folder/test/'metrics.json'
                    if p.is_file():
                        recorded=read_json(p)
                        require(recorded['weights_sha256']==sha(d/'weights/best.pt'), 'Test weights changed')
                        require(recorded.get('device','gpu')==args.eval_device, 'Test device mismatch')
                        print('Skip completed test:', d.name, test); continue
                    require((data/m/s/(test+'.yaml')).is_file(), f'Missing {test}.yaml')
                    log_name=f'{test}_cpu.log' if args.eval_device=='cpu' else f'{test}.log'
                    launch(meta_path,'evaluate',d/'logs'/log_name,test,args.eval_device)
                    refresh_summaries(out)
                continue
            yaml=data/m/s/'data.yaml'; require(yaml.is_file(), f'Missing {yaml}')
            meta={'mode':m,'source':s,'augmentation':a,'seed':seed,'manifest_sha256':manifest,
                  'weights':str(weights),'initial_weights_sha256':initial_sha, 'dataset_snapshot':snapshot,
                  'ultralytics':EXPECTED_ULTRALYTICS,'torch':EXPECTED_TORCH,'albumentations_custom':[],
                  'train_args':{**BASE,**(ON if a=='on' else OFF),'seed':seed,'data':str(yaml),
                                'project':str(out),'name':d.name,'exist_ok':True}}
            if (d/'completed.json').is_file():
                require(read_json(meta_path)==meta, f'Completed job config changed: {d}')
                require(read_json(d/'completed.json')['best_weights_sha256']==sha(d/'weights/best.pt'), 'Best weights changed')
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
