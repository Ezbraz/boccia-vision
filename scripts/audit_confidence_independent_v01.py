"""Boccia Vision v01 — auditoria independente Generic, CPU only.
Coloque em scripts/ ao lado de evaluate_experiment_cpu.py. Dry-run por padrão.
Os limiares individuais vêm exclusivamente da validação. Uma inferência por
modelo/teste; métricas, matrizes e localização recalculadas sem retreinar.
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

VERSION = '8.4.216'
MATCHING_ALGORITHM = 'ultralytics_8_4_216_confidence_greedy_v1'
SEEDS = (42, 123, 2026, 13, 18)
SOURCES = ('real', 'synthetic', 'hybrid')
TESTS = ('test_real', 'test_p1p2', 'test_synthetic', 'test_blue')
CONFS = (0.001, 0.10, 0.25, 0.50, 0.75)
SIZE_NAMES = ('<=8', '8-16', '16-32', '>32')


def cpu_validation_kwargs():
    """Argumentos de inferência compartilhados pelos testes e pela validação complementar."""
    return dict(imgsz=960, batch=2, device='cpu', workers=0, conf=.001, iou=.7, max_det=300,
                rect=False, quantize=32, augment=False, single_cls=False, agnostic_nms=False,
                save_json=False, save_txt=False, verbose=False)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def ratio(a, b):
    return a / b if b else None


def scores(tp, fp, fn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision_at_conf=ratio(tp, tp+fp), recall_at_conf=ratio(tp, tp+fn),
                f1_at_conf=ratio(2*tp, 2*tp+fp+fn))


def load_thresholds(paths):
    selected = {}
    for path in paths:
        for r in read_csv(path):
            if r['threshold_type'] not in ('optimal', 'fixed+optimal'):
                continue
            n = r['run']
            require(n not in selected, f'Duplicate validation optimum: {n}')
            c = float(r['optimal_conf'])
            require(math.isfinite(c) and CONFS[0] <= c < 1 and abs(float(r['confidence'])-c) < 1e-10,
                    f'Invalid validation threshold: {n}')
            require(r['split']=='val' and int(r['images'])==125 and int(r['gt_instances'])==1006,
                    f'Unexpected validation set: {n}')
            require(r['ultralytics']==VERSION and float(r['match_iou'])==.5 and float(r['nms_iou'])==.7
                    and int(r['max_det'])==300 and int(r['imgsz'])==960, f'Audit protocol mismatch: {n}')
            for k in ('weights_sha256','manifest_sha256','validation_fingerprint'):
                require(len(r[k])==64 and all(x in '0123456789abcdef' for x in r[k]), f'Invalid {k}: {n}')
            selected[n]=r
    require(selected, 'No validation optimum rows found')
    require(len({r['validation_fingerprint'] for r in selected.values()})==1, 'Mixed validation fingerprints')
    require(len({r['manifest_sha256'] for r in selected.values()})==1, 'Mixed manifests in validation CSVs')
    return selected


def load_test_summary(path):
    out={}
    for r in read_csv(path):
        k=(r['run'],r['test'])
        require(k not in out, f'Duplicate test summary: {k}')
        out[k]=r
    return out


def match_boxes(gt_boxes, pred_boxes, confidences, conf, np):
    """Return (GT index, original prediction index, IoU) in GT order."""
    from ultralytics.utils.metrics import box_iou

    keep = confidences > conf
    original_indices = np.flatnonzero(keep.cpu().numpy())
    if not len(gt_boxes) or not len(original_indices):
        return []

    iou = box_iou(gt_boxes, pred_boxes[keep]).cpu().numpy()
    candidates = np.flatnonzero((iou > .5).any(axis=0))
    filtered_conf = confidences[keep].cpu().numpy()
    order = np.argsort(-filtered_conf[candidates], kind='stable')
    pairs = []
    for det_idx in candidates[order]:
        gt_idx = int(iou[:, det_idx].argmax())
        overlap = float(iou[gt_idx, det_idx])
        if overlap > .5:
            pairs.append((gt_idx, int(original_indices[det_idx]), overlap))
            iou[gt_idx] = 0
    return sorted(pairs)


def size_bin(d):
    return 0 if d<=8 else 1 if d<=16 else 2 if d<=32 else 3


def stats(values,np):
    if not len(values):
        return dict(mean=None,median=None,rmse=None,p95=None)
    a=np.asarray(values,dtype=float)
    return dict(mean=float(a.mean()),median=float(np.median(a)),rmse=float(np.sqrt(np.mean(a*a))),p95=float(np.percentile(a,95)))


def aggregate(samples, conf, key, cm_cls, np, out, plots):
    cm=cm_cls(names={0:'ball'})
    per_image=[]; matches=[]
    sizes=[dict(gt=0,tp=0) for _ in SIZE_NAMES]
    capped=0
    for sample in samples:
        fname,pred,gt,p_orig,g_orig=sample
        # Preserve native convention for the threshold and the association.
        before=cm.matrix.copy()
        cm.process_batch({k:v.clone() for k,v in pred.items()}, {k:v.clone() for k,v in gt.items()}, conf=conf,iou_thres=.5)
        delta=cm.matrix-before
        tp,fp,fn=map(int,(delta[0,0],delta[0,1],delta[1,0]))
        confs=pred['conf'].numpy().reshape(-1)
        retained=int((pred['conf']>conf).sum().item())
        g=gt['bboxes'].numpy().reshape(-1,4)
        p=pred['bboxes'].numpy().reshape(-1,4)
        require(len(gt['cls'])==len(g) and len(pred['cls'])==len(p), f'Unexpected tensor shapes: {fname}')
        pairs=match_boxes(gt['bboxes'],pred['bboxes'],pred['conf'],conf,np)
        # Fail rather than silently mixing inconsistent spatial and count metrics.
        require((len(pairs),retained-len(pairs),len(g)-len(pairs))==(tp,fp,fn),
                f'Native/custom matching disagreement: {fname}, conf={conf}. '
                f'Native={(tp,fp,fn)}, custom={(len(pairs),retained-len(pairs),len(g)-len(pairs))}')
        require(tp+fn==len(g),f'GT accounting mismatch: {fname}')
        d=np.sqrt(np.maximum(0,g[:,2]-g[:,0])*np.maximum(0,g[:,3]-g[:,1]))
        for z in d:
            sizes[size_bin(float(z))]['gt']+=1
        for gi,pi,iou in pairs:
            sizes[size_bin(float(d[gi]))]['tp']+=1
            gb=g_orig[gi]; pb=p_orig[pi]
            gc=(gb[:2]+gb[2:])/2; pc=(pb[:2]+pb[2:])/2
            e=float(np.linalg.norm(pc-gc)); denom=float(np.sqrt(max(0,gb[2]-gb[0])*max(0,gb[3]-gb[1])))
            matches.append(dict(**key,image=fname,gt_index=gi,pred_index=pi,pred_conf=float(confs[pi]),
                                iou=float(iou),gt_center_x=float(gc[0]),gt_center_y=float(gc[1]),
                                pred_center_x=float(pc[0]),pred_center_y=float(pc[1]),center_error_px=e,
                                center_error_norm=ratio(e,denom),gt_size_input_px=float(d[gi]),
                                gt_size_original_px=denom,size_bin=SIZE_NAMES[size_bin(float(d[gi]))]))
        capped+=int(len(p)>=300)
        per_image.append(dict(**key,image=fname,gt_instances=len(g),predictions=tp+fp,
                              **scores(tp,fp,fn),all_gt_detected=int(fn==0),no_fp=int(fp==0),perfect=int(fp==0 and fn==0)))
    n=len(samples); tp,fp,fn=map(int,(cm.matrix[0,0],cm.matrix[0,1],cm.matrix[1,0]))
    summary=dict(**key,images=n,gt_instances=tp+fn,**scores(tp,fp,fn),fp_per_image=fp/n,fn_per_image=fn/n,
                 all_gt_detected_rate=sum(r['all_gt_detected'] for r in per_image)/n,
                 no_fp_rate=sum(r['no_fp'] for r in per_image)/n,perfect_image_rate=sum(r['perfect'] for r in per_image)/n,
                 images_at_max_det_baseline=capped)
    loc=dict(**key,matched_count=tp,normalized_count=sum(r['center_error_norm'] is not None for r in matches),
             iou_mean=ratio(sum(r['iou'] for r in matches),tp))
    for field in ('center_error_px','center_error_norm'):
        loc.update({f'{field}_{k}':v for k,v in stats([r[field] for r in matches if r[field] is not None],np).items()})
    bysize=[dict(**key,size_bin=b,gt_instances=z['gt'],tp=z['tp'],fn=z['gt']-z['tp'],recall=ratio(z['tp'],z['gt']))
            for b,z in zip(SIZE_NAMES,sizes)]
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'matrix.csv',[dict(predicted_true='ball',ball=tp,background=fp),dict(predicted_true='background',ball=fn,background='')])
    if plots:
        cm.plot(save_dir=out,normalize=False); cm.plot(save_dir=out,normalize=True)
    return summary,loc,bysize,per_image,matches


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--validation-csv',type=Path,nargs='+',required=True,help='CSV(s) da auditoria val; caminhos relativos à raiz ou absolutos')
    p.add_argument('--test-summary',type=Path,default=Path('runs/evaluation_cpu_v01/summary_tests_cpu.csv'))
    p.add_argument('--output',type=Path,default=Path('runs/confidence_audit_independent_v01_confidence_greedy'))
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=list(SEEDS))
    p.add_argument('--sources',nargs='+',choices=SOURCES,default=list(SOURCES))
    p.add_argument('--augmentation',choices=('off','on','both'),default='both')
    p.add_argument('--tests',nargs='+',choices=TESTS,default=list(TESTS))
    p.add_argument('--device',choices=('cpu',),default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--export-predictions-reference', type=Path,
                   help='Exporta caixas operacionais em uma nova saída, após conferir uma auditoria corrigida existente.')
    p.add_argument('--run',action='store_true')
    return p


MATCH_FIELDS=['run','source','augmentation','seed','test','confidence','threshold_type','image','gt_index','pred_index','pred_conf','iou','gt_center_x','gt_center_y','pred_center_x','pred_center_y','center_error_px','center_error_norm','gt_size_input_px','gt_size_original_px','size_bin']
OUTPUTS=('summary_confidence.csv','summary_localization.csv','summary_by_size.csv','per_image.csv','matched_detections.csv')
PREDICTION_FIELDS = ('image', 'pred_index', 'class_id', 'pred_conf', 'status', 'gt_index', 'iou', 'x1', 'y1', 'x2', 'y2')


def prediction_rows(samples, confidence, matched):
    pairs = {(row['image'], row['pred_index']): row for row in matched}
    for image, pred, _, original, _ in samples:
        for idx in (pred['conf'] > confidence).nonzero().flatten().tolist():
            row = pairs.get((image, idx))
            yield dict(image=image, pred_index=idx, class_id=int(pred['cls'][idx]), pred_conf=float(pred['conf'][idx]),
                       status='TP' if row else 'FP', gt_index=row['gt_index'] if row else None,
                       iou=row['iou'] if row else None,
                       **dict(zip(('x1','y1','x2','y2'), map(float, original[idx]))))


def check_prediction_reference(details, matched, reference, provenance, ev):
    metadata = ev.read_json(reference/'completed.json')['provenance']
    for field in ('run','test','weights_sha256','manifest_sha256','test_sha256','validation_fingerprint',
                  'validation_optimal_conf','validation_device','torch','ultralytics','threads','protocol','matching_algorithm'):
        require(metadata[field] == provenance[field], f'Reference prediction provenance mismatch: {field}')

    def indexed(rows, extras):
        out = {}
        for row in rows:
            key = (row['image'], row['threshold_type'], float(row['confidence']), *(int(row[k]) for k in extras))
            require(key not in out, f'Duplicate prediction reference row: {key}')
            out[key] = row
        return out

    reference_images = reference/'per_image.csv'
    reference_pairs = reference/'matched_detections.csv'
    old, new = (indexed(rows, ()) for rows in (read_csv(reference_images), details))
    require(old.keys() == new.keys(), 'Reference per-image coverage changed')
    require(all(all(int(old[key][field]) == int(new[key][field]) for field in ('tp','fp','fn'))
                for key in old), 'Reference per-image counts changed')
    old, new = (indexed(rows, ('gt_index','pred_index')) for rows in (read_csv(reference_pairs), matched))
    require(old.keys() == new.keys(), 'Reference pair identities changed')
    for key in old:
        for field in ('iou','pred_conf','pred_center_x','pred_center_y'):
            require(math.isclose(float(old[key][field]), float(new[key][field]), rel_tol=0, abs_tol=1e-6),
                    f'Reference pair changed: {key}/{field}')
    return {name: ev.sha(reference/name) for name in ('completed.json','per_image.csv','matched_detections.csv')}


def audit_one(args,ev,job,run,test,files,provenance,prior,optimal,target,YOLO,Validator,CM,ops,np):
    samples=[]
    class Capture(Validator):
        def update_metrics(self,preds,batch):
            for i,pred in enumerate(preds):
                gt=self._prepare_batch(i,batch)
                pp={k:pred[k].detach().cpu().clone() for k in ('bboxes','cls','conf')}
                gg={k:gt[k].detach().cpu().clone() for k in ('bboxes','cls')}
                require(bool((pp['cls']==0).all()) and bool((gg['cls']==0).all()),'Expected Generic class 0')
                shape=tuple(batch['img'].shape[2:])
                ori=batch['ori_shape'][i]; pad=batch['ratio_pad'][i]
                p_orig=ops.scale_boxes(shape,pp['bboxes'].clone(),ori,ratio_pad=pad).numpy()
                g_orig=ops.scale_boxes(shape,gg['bboxes'].clone(),ori,ratio_pad=pad).numpy()
                samples.append((Path(gt['im_file']).name,pp,gg,p_orig,g_orig))
            return super().update_metrics(preds,batch)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='boccia_audit_',dir=target) as tmp:
        stage=Path(tmp)
        (stage/'images/test').mkdir(parents=True); (stage/'labels/test').mkdir(parents=True)
        for image,label,ih,lh in files:
            di=stage/'images/test'/image.name; dl=stage/'labels/test'/label.name
            shutil.copy2(image,di); shutil.copy2(label,dl)
            require(ev.sha(di)==ih and ev.sha(dl)==lh,f'Copy changed: {image.name}')
        weights=stage/'best.pt'; shutil.copy2(run/'weights/best.pt',weights)
        require(ev.sha(weights)==provenance['weights_sha256'],'Checkpoint copy mismatch')
        yaml=stage/'data.yaml'
        yaml.write_text('path: '+json.dumps(stage.as_posix(),ensure_ascii=False)+'\ntrain: images/test\nval: images/test\ntest: images/test\nnames: {0: ball}\n',encoding='utf-8')
        model=YOLO(str(weights))
        require(len(model.names)==1,'Expected Generic checkpoint')
        # Same explicit inference parameters as validation audit; rect=False may differ from old independent evaluator.
        metrics=model.val(validator=Capture,data=str(yaml),split='test',plots=not args.no_plots,
                          project=str(target),name='baseline',exist_ok=True,**cpu_validation_kwargs())
        ap50=float(metrics.box.map50); ap=float(metrics.box.map)
        require(math.isfinite(ap50) and math.isfinite(ap),'Nonfinite baseline AP')
        del model,metrics; gc.collect()
    require(len(samples)==len(files) and {x[0] for x in samples}=={x[0].name for x in files},'Captured image list differs')
    # Verify number of GTs per image against original YOLO annotations.
    expected={i.name:sum(bool(x.strip()) for x in l.read_text(encoding='utf-8-sig').splitlines()) for i,l,_,_ in files}
    for fname,_,gt,_,_ in samples:
        require(len(gt['cls'])==expected[fname],f'GT count changed in validator: {fname}')
    require(ev.sha(run/'weights/best.pt')==provenance['weights_sha256'],'Original checkpoint changed')
    rows=[]; locs=[]; sizes=[]; details=[]; matched=[]
    m,s,a,seed=job
    thresholds=[(c,'fixed',f'conf_{c:g}') for c in CONFS]+[(optimal,'validation_optimal','conf_validation_optimal')]
    for c,kind,folder in thresholds:
        key=dict(run=run.name,source=s,augmentation=a,seed=seed,test=test,confidence=c,threshold_type=kind)
        su,lo,si,de,ma=aggregate(samples,c,key,CM,np,target/folder,not args.no_plots)
        su.update(dict(weights_sha256=provenance['weights_sha256'],manifest_sha256=provenance['manifest_sha256'],
                       test_sha256=provenance['test_sha256'],validation_fingerprint=provenance['validation_fingerprint'],
                       validation_optimal_conf=optimal,device='cpu',imgsz=960,match_iou=.5,nms_iou=.7,max_det=300,
                       ultralytics=VERSION,matching_algorithm=MATCHING_ALGORITHM,map50_baseline=ap50,map50_95_baseline=ap,
                       prior_map50_95=float(prior['metrics/mAP50-95(B)']),
                       map50_95_difference=ap-float(prior['metrics/mAP50-95(B)'])))
        rows.append(su); locs.append(lo); sizes.extend(si); details.extend(de); matched.extend(ma)
        print(f'  {kind} {c:.6f}: TP={su["tp"]} FP={su["fp"]} FN={su["fn"]}',flush=True)
    baseline=rows[0]
    for r in rows:
        r['fp_reduction_vs_0001']=ratio(baseline['fp']-r['fp'],baseline['fp'])
        r['recall_change_vs_0001']=None if r['recall_at_conf'] is None else r['recall_at_conf']-baseline['recall_at_conf']
    for fname,data in zip(OUTPUTS,(rows,locs,sizes,details,matched)):
        write_csv(target/fname,data,MATCH_FIELDS if fname=='matched_detections.csv' else None)
    completion = dict(provenance=provenance, elapsed_seconds=time.monotonic()-start, rows=6)
    if args.export_predictions_reference:
        reference = (args.root/args.export_predictions_reference)/run.name/test
        completion['prediction_reference_sha256'] = check_prediction_reference(details, matched, reference, provenance, ev)
        operating = [row for row in matched if row['threshold_type']=='validation_optimal']
        predictions = target/'predictions.csv'
        write_csv(predictions, list(prediction_rows(samples, optimal, operating)), PREDICTION_FIELDS)
        completion['predictions_sha256'] = ev.sha(predictions)
    write_json(target/'completed.json',completion)


def refresh(out,targets):
    for f in OUTPUTS:
        paths=[t/f for t in targets if (t/'completed.json').is_file()]
        if not paths: continue
        dst=out/f; tmp=dst.with_suffix('.csv.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as fo:
            writer=None; fields=None
            for path in paths:
                with path.open(encoding='utf-8-sig',newline='') as fi:
                    reader=csv.DictReader(fi)
                    if writer is None:
                        fields=reader.fieldnames; writer=csv.DictWriter(fo,fieldnames=fields); writer.writeheader()
                    require(reader.fieldnames==fields,f'Output schema mismatch: {path}')
                    writer.writerows(reader)
        tmp.replace(dst)


def main():
    args=parser().parse_args(); root=args.root.resolve(); out=root/args.output
    require(args.threads>=1,'Threads must be positive')
    for values in (args.seeds,args.sources,args.tests): require(len(values)==len(set(values)),'Duplicate selector')
    import evaluate_experiment_cpu as ev
    thresholds=load_thresholds([root/x for x in args.validation_csv]); prior=load_test_summary(root/args.test_summary)
    data=root/'data/processed/experiment_v01_seed42'; runs=root/'runs/experiment_v01'
    manifest=data/'split_manifest.csv'; mh=ev.sha(manifest); manifest_rows=ev.load_manifest(manifest)
    jobs=[]; checked={}; common={}
    for seed in args.seeds:
        for source in args.sources:
            for aug in (('off','on') if args.augmentation=='both' else (args.augmentation,)):
                job=('generic',source,aug,seed); run=runs/ev.name(job)
                meta,complete=ev.check_run(run,job,mh); wh=ev.sha(run/'weights/best.pt')
                vr=thresholds.get(run.name); require(vr is not None,f'Missing validation threshold: {run.name}')
                require(vr['weights_sha256']==wh and vr['manifest_sha256']==mh,f'Validation provenance mismatch: {run.name}')
                require(meta['ultralytics']==VERSION and int(meta['train_args']['imgsz'])==960 and int(meta['train_args']['batch'])==2,f'Training protocol mismatch: {run.name}')
                for test in args.tests:
                    ck=(source,test)
                    if ck not in checked: checked[ck]=ev.verify_test(data/'generic'/source,test,manifest_rows[test],'generic')
                    fp,files=checked[ck]; require(common.setdefault(test,fp)==fp,f'Different test across sources: {test}')
                    old=prior.get((run.name,test)); require(old is not None,f'Missing prior independent test: {run.name}/{test}')
                    require(old['weights_sha256']==wh and old['manifest_sha256']==mh and old['test_sha256']==fp,
                            f'Independent test provenance mismatch: {run.name}/{test}')
                    require(int(old['images'])==len(files) and int(old['epochs_completed'])==int(complete['epochs_completed']),f'Prior evaluation count mismatch: {run.name}/{test}')
                    prov=dict(run=run.name,test=test,weights_sha256=wh,manifest_sha256=mh,test_sha256=fp,
                              validation_fingerprint=vr['validation_fingerprint'],validation_optimal_conf=float(vr['optimal_conf']),
                              validation_device=vr['device'],torch=meta['torch'],ultralytics=VERSION,threads=args.threads,
                              plots=not args.no_plots,protocol='independent_generic_v1',
                              matching_algorithm=MATCHING_ALGORITHM,script_sha256=ev.sha(Path(__file__)))
                    target=out/run.name/test
                    jobs.append((job,run,test,files,prov,old,float(vr['optimal_conf']),target))
    if args.export_predictions_reference:
        require(len(jobs)==1, 'Prediction export requires exactly one run/test')
        reference_dir = (root/args.export_predictions_reference).resolve()
        require(not out.exists() and not out.resolve().is_relative_to(reference_dir),
                'Prediction export requires a new --output outside the reference audit')
        job, run, test, _, provenance, *_ = jobs[0]
        reference = reference_dir/run.name/test
        old = ev.read_json(reference/'completed.json')['provenance']
        require(all(old.get(k)==provenance[k] for k in provenance if k not in ('plots','script_sha256')),
                'Prediction reference provenance differs from requested audit')
        require(all((reference/f).is_file() for f in OUTPUTS),'Incomplete prediction reference audit')
    print(f'{len(jobs)} evaluations; {len(jobs)*6} threshold rows; {sum(len(j[3]) for j in jobs)} image inferences. Output: {out}',flush=True)
    if not args.run:
        print('Dry-run OK: paths, hashes and thresholds verified. No files changed. Add --run.'); return 0
    out.mkdir(parents=True,exist_ok=True); lock=out/'.audit.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f: f.write(str(os.getpid()))
    errors=[]; targets=[j[-1] for j in jobs]
    try:
        config_path = out/'audit_config.json'
        if config_path.exists():
            require(ev.read_json(config_path).get('matching_algorithm') == MATCHING_ALGORITHM,
                    f'Existing audit uses a different matching algorithm: {out}; use another --output')
        else:
            require(not any(out.glob('*/*/completed.json')) and not any((out/f).exists() for f in OUTPUTS),
                    f'Existing audit has no matching algorithm provenance: {out}; use another --output')
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
        for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[var]=str(args.threads)
        os.environ['YOLO_CONFIG_DIR']=str(out/'_ultralytics_config')
        import matplotlib; matplotlib.use('Agg')
        import numpy as np
        import torch,cv2,ultralytics
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect import DetectionValidator
        from ultralytics.utils.metrics import ConfusionMatrix
        from ultralytics.utils import ops
        require(ultralytics.__version__==VERSION,'Ultralytics version mismatch')
        require(not torch.cuda.is_available(),'CUDA visible in CPU-only process')
        torch.set_num_threads(args.threads); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
        require(all(j[4]['torch']==torch.__version__ for j in jobs),'PyTorch version mismatch')
        write_json(config_path,dict(**vars(args),matching_algorithm=MATCHING_ALGORITHM,
                                    validation_csv_hashes={str(x):ev.sha(root/x) for x in args.validation_csv},
                                    test_summary_sha256=ev.sha(root/args.test_summary)))
        for i,j in enumerate(jobs,1):
            job,run,test,files,prov,old,opt,target=j
            print(f'[{i}/{len(jobs)}] {run.name}/{test}',flush=True)
            try:
                if (target/'completed.json').is_file():
                    require(ev.read_json(target/'completed.json')['provenance']==prov,f'Existing result differs: {target}; use another --output')
                    require(all((target/f).is_file() for f in OUTPUTS),f'Missing output in {target}')
                    print('  SKIP completed'); continue
                target.parent.mkdir(parents=True,exist_ok=True)
                # Temporary directory inside parent; atomically promote on successful evaluation.
                with tempfile.TemporaryDirectory(prefix='.partial_',dir=target.parent) as tmp:
                    t=Path(tmp)/'result'; t.mkdir()
                    audit_one(args,ev,job,run,test,files,prov,old,opt,t,YOLO,DetectionValidator,ConfusionMatrix,ops,np)
                    require(not target.exists(),f'Output exists: {target}')
                    t.rename(target)
            except Exception as exc:
                import traceback
                errors.append(dict(run=run.name,test=test,error=str(exc),traceback=traceback.format_exc()))
                print(f'ERROR: {exc}',file=sys.stderr,flush=True)
                write_json(out/'errors.json',errors)
        # Include only selected jobs in consolidated CSVs; per-job outputs from other selections remain untouched.
        successful=[j[-1] for j in jobs if (j[-1]/'completed.json').is_file() and ev.read_json(j[-1]/'completed.json')['provenance']==j[4] and all((j[-1]/f).is_file() for f in OUTPUTS)]
        refresh(out,successful)
        write_json(out/'audit_status.json',dict(planned_evaluations=len(jobs),successful_evaluations=len(successful),failed_evaluations=len(errors),rows=6*len(successful),test_fingerprints=common))
        write_json(out/'errors.json',errors)
        return int(bool(errors) or len(successful)!=len(jobs))
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    try: sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted. Completed per-test results retained; rerun same command.',file=sys.stderr); sys.exit(130)
    except Exception as e:
        print(f'ERROR: {e}',file=sys.stderr); sys.exit(1)
