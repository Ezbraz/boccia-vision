#!/usr/bin/env python3
"""Auditoria complementar Generic em CPU, exclusiva para os gaps da Representação 05."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

if __package__:
    from . import recover_predictions_v01 as recovery
    from .recover_predictions_batch_v01 import exclusive_output, protect_output
else:
    import recover_predictions_v01 as recovery
    from recover_predictions_batch_v01 import exclusive_output, protect_output

audit, ev = recovery.audit, recovery.evaluator
PURPOSE = 'representation_05_gaps'
PROTOCOL = audit.cpu_validation_kwargs() | dict(
    threads=2, interop_threads=1, opencv_threads=1, match_iou=.5,
    ultralytics=audit.VERSION, matching_algorithm=audit.MATCHING_ALGORITHM,
)
PROTOCOL_SHA = hashlib.sha256(json.dumps(PROTOCOL,sort_keys=True).encode()).hexdigest()
METRICS = ('map50_baseline','map50_95_baseline','precision_at_conf','recall_at_conf','f1_at_conf')
RESULT_FIELDS = ('run','source','augmentation','seed','split','images','gt_instances','optimal_conf',
                 'device','imgsz','nms_iou','match_iou','max_det','ultralytics','matching_algorithm',
                 'torch','weights_sha256','manifest_sha256','validation_fingerprint','validation_files_sha256',
                 'protocol_sha256','purpose','origin','tp','fp','fn',*METRICS,'result_sha256')
ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=recovery.ROOT)
    p.add_argument('--output',type=Path,default=Path('runs/validation_cpu_comparison_v01'))
    p.add_argument('--models',nargs='+',help='IDs Generic exatos.')
    p.add_argument('--seeds',nargs='+',type=int,choices=audit.SEEDS,default=audit.SEEDS)
    p.add_argument('--sources',nargs='+',choices=audit.SOURCES,default=audit.SOURCES)
    p.add_argument('--augmentation',choices=('off','on','both'),default='both')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='Valida insumos e planeja sem gravar saídas. Padrão.')
    mode.add_argument('--run',action='store_true',help='Executa apenas as validações CPU pendentes.')
    return p


def require(flag,message):
    audit.require(flag,message)


def published_validation_index(path, thresholds):
    index={}
    for directory in sorted(path.iterdir()):
        status=directory/'audit_status.json'
        if not status.is_file():
            continue
        completion=ev.read_json(status)
        require(completion['failed_models']==0 and completion['planned_models']==completion['successful_models'],
                f'Lote original incompleto: {directory}')
        cfg=ev.read_json(directory/'audit_config.json')
        selected=[r for r in audit.read_csv(directory/'summary_confidence.csv')
                  if r['threshold_type'] in ('optimal','fixed+optimal')]
        for row in selected:
            name=row['run']
            if name not in thresholds:
                continue
            require(name not in index and row==thresholds[name],f'Limiar original duplicado ou divergente: {name}')
            folder=directory/name
            meta=ev.read_json(folder/'metadata.json')
            for field in ('run','device','ultralytics','weights_sha256','manifest_sha256','validation_fingerprint'):
                require(str(meta[field])==row[field],f'{field} divergente em {folder}')
            require(str(cfg['device'])==row['device'] and float(meta['optimal_conf'])==float(row['optimal_conf']),
                    f'Configuração de validação original divergente: {name}')
            for key,value in (('batch',2),('imgsz',960),('threads',2),('nms_iou',.7),('match_iou',.5),('max_det',300)):
                require(cfg[key]==value,f'Protocolo original divergente: {name}/{key}')
            # O pacote original não atesta a execução FP32 do pós-processamento completo,
            # o Torch efetivo, os controles de paralelismo nem o hash do código de pareamento.
            reason=('CPU original sem atestado de equivalência completa' if cfg['device']=='cpu'
                    else 'Validação original em GPU')
            files=[status,directory/'audit_config.json',directory/'summary_confidence.csv',folder/'metadata.json']
            index[name]=dict(device=row['device'],reuse_reason=reason,artifacts={str(f):ev.sha(f) for f in files})
    require(set(index)==set(thresholds),'Faltam metadados publicados das validações originais.')
    return index


def build_plan(args):
    root=args.root.resolve()
    out=(root/args.output).resolve()
    protect_output(root,out,root/'runs/prediction_recovery_v01')
    protect_output(root,out,root/'runs/prediction_recovery_pilot_v01')
    require(not out.exists() or out.is_dir(),'A saída precisa ser um diretório.')
    for values in (args.models or [],args.seeds,args.sources):
        require(len(values)==len(set(values)),'Seleção duplicada.')
    dependencies={name:version(name) for name in ('torch','ultralytics','opencv-python','numpy')}
    require(dependencies['ultralytics']==audit.VERSION,'Versão Ultralytics incompatível.')
    base=root/'data/processed/experiment_v01_seed42'
    manifest=base/'split_manifest.csv'
    thresholds_path=root/'runs/confidence_audit_v01/validation_thresholds_generic_v01.csv'
    thresholds=audit.load_thresholds([thresholds_path])
    original=published_validation_index(thresholds_path.parent,thresholds)
    references=recovery.build_plan(SimpleNamespace(root=root,output=out,seeds=audit.SEEDS,models=None,tests=audit.TESTS,
        reference=Path('runs/confidence_audit_independent_v01_greedy'),validation_csv=thresholds_path,
        test_summary=Path('runs/evaluation_cpu_v01/summary_tests_cpu.csv')),verify_existing=False)
    independent=Path(references['reference'])
    config_test=ev.read_json(independent/'audit_config.json')
    require(config_test['device']=='cpu' and config_test['threads']==2,'Testes de referência fora do protocolo CPU.')
    require(set(args.models or [])<=set(thresholds),'ID Generic inválido.')
    rows=sorted((r for r in audit.read_csv(manifest) if r['role']=='val'),key=lambda r:r['output_name'])
    labels={row['output_name']:int(row['annotations']) for row in rows}
    require(len(rows)==len(labels)==125 and sum(labels.values())==1006,'Validação deve ter 125 imagens e 1.006 GT.')
    verified={source:ev.verify_test(base/'generic'/source,'val',rows,'generic',yaml_name='data.yaml')
              for source in audit.SOURCES}
    require(len({item[0] for item in verified.values()})==1,'Validação materializada varia entre origens.')
    refs={}
    for task in references['jobs']:
        verify_test_protocol(independent,task)
        refs.setdefault(task['run'],[]).append(task)
    jobs=[]
    for name,(_,source,aug,seed) in recovery.selected_jobs(None,audit.SEEDS):
        ref=refs[name]
        require(len(ref)==4 and all(r['provenance']['threads']==2 and r['provenance']['torch']==dependencies['torch']
                                   for r in ref),f'Torch ou threads incompatíveis com os testes: {name}')
        vr=thresholds[name]
        fp,files=verified[source]
        jobs.append(dict(run=name, source=source, augmentation=aug, seed=seed,
                         selected=(not args.models or name in args.models) and seed in args.seeds and source in args.sources
                                  and args.augmentation in ('both',aug),
                         weights=root/'runs/experiment_v01'/name/'weights/best.pt', files=files, labels=labels,
                         original=vr, original_execution=original[name], validation_files_sha256=fp,
                         torch=dependencies['torch'], dependencies=dependencies,
                         tests={r['test']:r['reference_sha256']['completed.json'] for r in ref},
                         test_summaries={r['test']:r['reference_summary_sha256'] for r in ref},
                         test_audit_config_sha256=references['reference_config_sha256']))
    config=dict(purpose=PURPOSE,protocol=PROTOCOL,protocol_sha256=PROTOCOL_SHA,
                dependencies=dependencies,validation_csv=str(thresholds_path),
                validation_sha256=ev.sha(thresholds_path),manifest=str(manifest),manifest_sha256=ev.sha(manifest),
                independent_config_sha256=references['reference_config_sha256'])
    return out,jobs,config


def verify_test_protocol(directory,task):
    path=directory/task['run']/task['test']/'summary_confidence.csv'
    require(ev.sha(path)==task['reference_summary_sha256'],f'Resumo independente mudou: {path}')
    rows=[row for row in audit.read_csv(path) if row['threshold_type']=='validation_optimal']
    require(len(rows)==1,f'Limiar operacional duplicado ou ausente: {path}')
    row=rows[0]
    expected=task['provenance']
    for key in ('run','test','weights_sha256','manifest_sha256','test_sha256','validation_fingerprint',
                'ultralytics','matching_algorithm'):
        require(row[key]==expected[key],f'{key} divergente: {path}')
    require(row['device']=='cpu' and float(row['confidence'])==float(row['validation_optimal_conf'])
            ==expected['validation_optimal_conf'],'Dispositivo ou limiar independente divergente.')
    for key,value in (('imgsz',960),('match_iou',.5),('nms_iou',.7),('max_det',300)):
        require(float(row[key])==value,f'Protocolo de teste divergente: {path}/{key}')


def reference_identity(job):
    vr=job['original']
    return {k:job[k] for k in ('run','source','augmentation','seed','torch','validation_files_sha256')} | {
        k:vr[k] for k in ('weights_sha256','manifest_sha256','validation_fingerprint')
    } | dict(optimal_conf=float(vr['optimal_conf']),split='val',images=125,gt_instances=1006,
             protocol_sha256=PROTOCOL_SHA,purpose=PURPOSE,origin='executado_cpu',
             **{k:PROTOCOL[k] for k in ('device','imgsz','match_iou','max_det','ultralytics','matching_algorithm')},
             nms_iou=PROTOCOL['iou'])


def verify_result(result, expected):
    require(all(result.get(k)==v for k,v in expected.items()),'Identidade ou protocolo do resultado diverge.')
    tp,fp,fn=(result[k] for k in ('tp','fp','fn'))
    require(all(type(v) is int and v>=0 for v in (tp,fp,fn)) and tp+fn==1006,'Contagens inválidas.')
    for key,value in audit.scores(tp,fp,fn).items():
        require(result[key]==value,f'Métrica operacional divergente: {key}')
    for key in METRICS[:2]:
        require(0<=result[key]<=1,f'AP inválido: {key}')
    require(result['map50_baseline']>=result['map50_95_baseline'],'Ordem dos APs inválida.')


def load_published(path,job):
    require(path.resolve()==path and not path.is_symlink(),'Destino redirecionado.')
    marker=ev.read_json(path/'completed.json')
    require(marker['test_reference_sha256']==job['tests'] and
            marker['test_summary_sha256']==job['test_summaries'] and
            marker['test_audit_config_sha256']==job['test_audit_config_sha256'],'Referências independentes divergentes.')
    require(marker['original_execution']==job['original_execution'] and marker['dependencies']==job['dependencies'],
            'Artefatos de origem ou versões divergem.')
    require(set(marker['files_sha256'])=={'result.json','per_image.csv','operational/matrix.csv'},'Marcador incompleto.')
    for name,digest in marker['files_sha256'].items():
        file=path/name
        require(file.resolve()==file and digest==ev.sha(file),f'Arquivo alterado: {file}')
    result=ev.read_json(path/'result.json')
    verify_result(result,reference_identity(job))
    return result | dict(result_sha256=marker['files_sha256']['result.json'])


def configure_runtime(out,expected):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['YOLO_CONFIG_DIR']=str(out/'_ultralytics_config')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='2'
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils import ops
    from ultralytics.utils.metrics import ConfusionMatrix

    require(not torch.cuda.is_available() and torch.__version__==expected['torch']
            and ultralytics.__version__==audit.VERSION and np.__version__==expected['numpy'],
            'Runtime efetivo incompatível com a configuração registrada.')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    return YOLO, DetectionValidator, ConfusionMatrix, ops, np


def prepared_fingerprint(samples,image_sha):
    # Convenção da auditoria original: bytes de classes e caixas preparadas + hash da imagem.
    hashes=[]
    for name,_,gt,_,_ in samples:
        h=hashlib.sha256(image_sha[name].encode())
        h.update(gt['cls'].numpy().tobytes())
        h.update(gt['bboxes'].numpy().tobytes())
        hashes.append(h.hexdigest())
    return hashlib.sha256('\n'.join(sorted(hashes)).encode()).hexdigest()


def evaluate(job,target,runtime):
    YOLO,Validator,CM,ops,np=runtime
    expected=reference_identity(job)
    samples=[]

    class Capture(Validator):
        def update_metrics(self,preds,batch):
            for i,pred in enumerate(preds):
                gt=self._prepare_batch(i,batch)
                pp={k:pred[k].detach().cpu().clone() for k in ('bboxes','cls','conf')}
                gg={k:gt[k].detach().cpu().clone() for k in ('bboxes','cls')}
                require(bool((pp['cls']==0).all()) and bool((gg['cls']==0).all()),'Classe Generic inválida.')
                shape,ori,pad=tuple(batch['img'].shape[2:]),batch['ori_shape'][i],batch['ratio_pad'][i]
                p_orig,g_orig=(ops.scale_boxes(shape,r['bboxes'].clone(),ori,ratio_pad=pad).numpy()
                               for r in (pp,gg))
                samples.append((Path(gt['im_file']).name,pp,gg,p_orig,g_orig))
            return super().update_metrics(preds,batch)

    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='.val_',dir=target) as directory:
        stage=Path(directory)
        (stage/'images/val').mkdir(parents=True)
        (stage/'labels/val').mkdir(parents=True)
        hashes={}
        for image,label,ih,lh in job['files']:
            for source,dest,digest in ((image,stage/'images/val'/image.name,ih),(label,stage/'labels/val'/label.name,lh)):
                shutil.copy2(source,dest)
                require(ev.sha(dest)==digest,f'Arquivo mudou na cópia: {source}')
            hashes[image.name]=ih
        weights=stage/'best.pt'
        shutil.copy2(job['weights'],weights)
        require(ev.sha(weights)==expected['weights_sha256'],'Checkpoint mudou na cópia.')
        data=stage/'data.yaml'
        data.write_text('path: '+json.dumps(stage.as_posix(),ensure_ascii=False)+
                        '\ntrain: images/val\nval: images/val\nnames: {0: ball}\n',encoding='utf-8')
        model=YOLO(str(weights))
        require(len(model.names)==1,'Checkpoint fora da taxonomia Generic.')
        metrics=model.val(validator=Capture,data=str(data),split='val',plots=False,
                          project=str(stage),name='baseline',exist_ok=True,**audit.cpu_validation_kwargs())
        ap50,ap95=float(metrics.box.map50),float(metrics.box.map)
    seen={name:len(gt['cls']) for name,_,gt,_,_ in samples}
    require(len(samples)==len(seen) and seen==job['labels'],'Imagens ou contagens preparadas divergentes.')
    require(prepared_fingerprint(samples,hashes)==expected['validation_fingerprint'],
            'Fingerprint preparado diverge da validação original.')
    require(ev.sha(job['weights'])==expected['weights_sha256'],'Checkpoint original mudou.')
    summary,_,_,details,_=audit.aggregate(samples,expected['optimal_conf'],dict(run=job['run']),
                                         CM,np,target/'operational',False)
    result=expected | {k:summary[k] for k in ('tp','fp','fn',*METRICS[2:])}
    result.update(map50_baseline=ap50,map50_95_baseline=ap95)
    verify_result(result,expected)
    audit.write_json(target/'result.json',result)
    audit.write_csv(target/'per_image.csv',details)
    audit.write_json(target/'completed.json',dict(elapsed_seconds=time.monotonic()-start,
        test_reference_sha256=job['tests'],test_summary_sha256=job['test_summaries'],
        test_audit_config_sha256=job['test_audit_config_sha256'],
        original_execution=job['original_execution'],dependencies=job['dependencies'],script_sha256=ev.sha(Path(__file__)),
        files_sha256={f:ev.sha(target/f) for f in ('result.json','per_image.csv','operational/matrix.csv')}))


def summarize(out,jobs,results,errors,config):
    summary=[results[j['run']] for j in jobs if j['run'] in results]
    audit.write_csv(out/'validation_cpu_summary.csv',summary,RESULT_FIELDS)
    comparison=[]
    coverage=[]
    for job in jobs:
        name=job['run']
        new=results.get(name,{})
        coverage.append(dict(run=name,selected=job['selected'],original_device=job['original_execution']['device'],
            status='verificado' if new else 'erro' if any(e['run']==name for e in errors) else 'pendente',
            original_reused=False,reuse_reason=job['original_execution']['reuse_reason']))
        for metric in METRICS:
            a,b=job['original'][metric],new.get(metric)
            comparison.append(dict(run=name,metric=metric,original_device=job['original_execution']['device'],
                                   original=a,comparison_cpu=b,delta_pp=(b-float(a))*100 if a and b is not None else None))
    audit.write_csv(out/'comparison_original_vs_cpu.csv',comparison)
    audit.write_csv(out/'coverage.csv',coverage)
    audit.write_json(out/'errors.json',errors)
    audit.write_json(out/'audit_status.json',dict(purpose=config['purpose'],total=len(jobs),verified=len(results),
                    original_reused=0,executado_cpu=len(results),pending=len(jobs)-len(results),errors=len(errors)))


def existing(out,jobs):
    results={}
    for job in jobs:
        path=out/job['run']
        require(path.resolve()==path and not path.is_symlink(),f'Destino redirecionado: {path}')
        if path.exists():
            results[job['run']]=load_published(path,job)
    return results


def main(argv=None):
    args=parser().parse_args(argv)
    out,jobs,config=build_plan(args)
    results=existing(out,jobs)
    pending=[job for job in jobs if job['selected'] and job['run'] not in results]
    for job in jobs:
        print(f"{job['run']}: {job['original_execution']['device']} · "
              + ('CPU complementar verificada' if job['run'] in results else job['original_execution']['reuse_reason']))
    print(f'{len(jobs)} validações · 0 originais reaproveitadas · {len(results)} completas · {len(pending)} pendentes selecionadas.')
    if not args.run:
        print('Dry-run: nenhuma inferência executada. Fingerprint preparado será conferido antes da publicação.')
        return 0
    out.mkdir(parents=True,exist_ok=True)
    with exclusive_output(out):
        for name in ('audit_config.json','errors.json','coverage.csv','audit_status.json',
                     'validation_cpu_summary.csv','comparison_original_vs_cpu.csv'):
            require((out/name).resolve()==out/name and not (out/name).is_symlink(),f'Controle redirecionado: {name}')
        results=existing(out,jobs)
        config_path=out/'audit_config.json'
        if config_path.is_file():
            require(ev.read_json(config_path)==config,'Configuração da geração existente diverge.')
        else:
            require(not results,'Resultados existentes sem audit_config.json.')
            audit.write_json(config_path,config)
        errors=[]
        summarize(out,jobs,results,errors,config)
        pending=[job for job in pending if job['run'] not in results]
        if pending:
            try:
                runtime=configure_runtime(out,config['dependencies'])
            except ERRORS as exc:
                errors.append(dict(run='*',error=str(exc)))
                summarize(out,jobs,results,errors,config)
                raise
            for job in pending:
                name=job['run']
                try:
                    with tempfile.TemporaryDirectory(prefix='.partial_',dir=out) as tmp:
                        target=Path(tmp)/'result'
                        target.mkdir()
                        evaluate(job,target,runtime)
                        result=load_published(target,job)
                        require(not (out/name).exists(),f'Já existe saída para {name}')
                        target.rename(out/name)
                        results[name]=result
                except ERRORS as exc:
                    errors.append(dict(run=name,error=str(exc)))
                    print(f'ERRO {name}: {exc}',file=sys.stderr)
                finally:
                    summarize(out,jobs,results,errors,config)
    return int(bool(errors))


if __name__=='__main__':
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit(f'ERRO: {exc}')
