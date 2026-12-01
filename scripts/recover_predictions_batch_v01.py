#!/usr/bin/env python3
"""Recupera e consolida previsões Generic v01. A execução exige --run."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

if __package__:
    from . import recover_predictions_v01 as recovery
else:
    import recover_predictions_v01 as recovery

audit, evaluator = recovery.audit, recovery.evaluator
PILOT = ('generic_hybrid_aug_on_seed42', 'test_p1p2')
PILOT_SHA256 = 'e52b8a3d48d16603ce8036c1d157ccad4074f006fd44990223f4d937d9db2ea0'
FILES = ('predictions.csv', 'completed.json')
ERRORS = (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError)
FIELDS = ('run','test','seed','source','augmentation','selected','state','origin','images',
          'predictions','tp','fp','fn','elapsed_seconds','action_seconds','predictions_path','completed_path',
          'predictions_sha256','completed_sha256','weights_sha256','manifest_sha256','test_sha256',
          'confidence','matching_algorithm','exporter_sha256','reference_summary_sha256','error')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=recovery.ROOT)
    p.add_argument('--output', type=Path, default=Path('runs/prediction_recovery_v01'))
    p.add_argument('--pilot-dir', type=Path, default=Path('runs/prediction_recovery_pilot_v01'))
    p.add_argument('--seeds', nargs='+', type=int, choices=audit.SEEDS, default=audit.SEEDS)
    p.add_argument('--sources', nargs='+', choices=audit.SOURCES, default=audit.SOURCES)
    p.add_argument('--augmentation', choices=('off','on','both'), default='both')
    p.add_argument('--tests', nargs='+', choices=audit.TESTS, default=audit.TESTS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Valida e planeja sem gravar arquivos. É o padrão.')
    mode.add_argument('--import-pilot', action='store_true', help='Consolida apenas o piloto aprovado, sem inferência.')
    mode.add_argument('--run', action='store_true', help='Executa as combinações selecionadas e pendentes em CPU.')
    return p


def selected(job, args):
    return (job['seed'] in args.seeds and job['source'] in args.sources and job['test'] in args.tests
            and args.augmentation in ('both',job['augmentation']))


def catalog(args):
    for values in (args.seeds,args.sources,args.tests):
        audit.require(len(values)==len(set(values)), 'Seletores não podem conter duplicatas.')
    # Valida o catálogo inteiro para que cobertura e retomada sejam globais, também em execuções parciais.
    spec = SimpleNamespace(root=args.root, output=args.output, seeds=audit.SEEDS, models=None, tests=audit.TESTS,
                           reference=Path('runs/confidence_audit_independent_v01_greedy'),
                           validation_csv=Path('runs/confidence_audit_v01/validation_thresholds_generic_v01.csv'),
                           test_summary=Path('runs/evaluation_cpu_v01/summary_tests_cpu.csv'))
    return recovery.build_plan(spec,verify_existing=False)


def protect_output(root, out, pilot):
    protected = [pilot, root/'data', root/'runs/experiment_v01', root/'runs/evaluation_cpu_v01']
    protected.extend((root/'runs').glob('confidence_audit*'))
    for path in protected:
        path=path.resolve()
        audit.require(not (out.is_relative_to(path) or path.is_relative_to(out)),
                      f'A saída consolidada deve ficar separada de {path}.')


def target_path(out, job):
    path = out/job['run']/job['test']
    audit.require(path.resolve()==path and not path.is_symlink(),f'Saída redirecionada: {path}')
    return path


def operating_rows(path, confidence):
    for row in audit.read_csv(path):
        if row['threshold_type']=='validation_optimal':
            audit.require(float(row['confidence'])==confidence, f'Limiar operacional divergente: {path}')
            yield row


def verify(target, job, reference):
    for path in (target, *(target/file for file in FILES)):
        audit.require(path.resolve()==path and not path.is_symlink(),f'Artefato redirecionado: {path}')
    digest = recovery.checked_target(target,job)
    marker = evaluator.read_json(target/'completed.json')
    duration = float(marker['elapsed_seconds'])
    exporter=marker['provenance']['script_sha256']
    audit.require(int(marker['rows'])==6 and math.isfinite(duration) and duration>=0
                  and len(exporter)==64 and set(exporter)<=set('0123456789abcdef'),'Marcador incompleto.')
    confidence=job['provenance']['validation_optimal_conf']
    originals=reference/job['run']/job['test']
    audit.require(all(evaluator.sha(originals/name)==digest for name,digest in job['reference_sha256'].items()),
                  'Arquivos de referência mudaram durante a verificação.')
    per_image={}
    for row in operating_rows(originals/'per_image.csv',confidence):
        key=row['image']
        audit.require(key not in per_image,'Imagem duplicada na referência.')
        per_image[key]=(int(row['tp']),int(row['fp']),int(row['fn']))
    audit.require(len(per_image)==job['images'],'Cobertura de imagens diverge da referência.')
    pairs={}
    for row in operating_rows(originals/'matched_detections.csv',confidence):
        key=(row['image'],int(row['pred_index']))
        audit.require(key not in pairs,'Par duplicado na referência.')
        pairs[key]=row
    counts={image:[0,0] for image in per_image}
    seen=set()
    for row in audit.read_csv(target/'predictions.csv'):
        image=row['image']
        key=(image,int(row['pred_index']))
        audit.require(image in counts and key not in seen and key[1]>=0 and int(row['class_id'])==0,
                      'Identificador, classe ou duplicata nas previsões.')
        seen.add(key)
        conf=float(row['pred_conf'])
        x1,y1,x2,y2=(float(row[k]) for k in ('x1','y1','x2','y2'))
        audit.require(confidence<conf<=1 and all(math.isfinite(x) for x in (x1,y1,x2,y2))
                      and 0<=x1<=x2 and 0<=y1<=y2,'Coordenadas ou confiança inválidas.')
        pair=pairs.pop(key,None)
        if row['status']=='TP':
            audit.require(pair is not None and int(row['gt_index'])==int(pair['gt_index']),'Pareamento divergente.')
            audit.require(all(math.isclose(float(row[k]),float(pair[k]),abs_tol=1e-6,rel_tol=0)
                              for k in ('iou','pred_conf')), 'IoU ou confiança do par diverge.')
            audit.require(all(math.isclose(v,float(pair[k]),abs_tol=.001,rel_tol=0) for v,k in
                              (((x1+x2)/2,'pred_center_x'),((y1+y2)/2,'pred_center_y'))),
                          'Centro da previsão diverge.')
            counts[image][0]+=1
        else:
            audit.require(row['status']=='FP' and pair is None and not row['gt_index'] and not row['iou'],
                          'Falso positivo diverge dos pareamentos.')
            counts[image][1]+=1
    audit.require(not pairs and all(tuple(counts[key])==row[:2] for key,row in per_image.items()),
                  'Previsões não cobrem as contagens operacionais por imagem.')
    tp,fp,fn=(sum(row[i] for row in per_image.values()) for i in range(3))
    return dict(predictions=len(seen),tp=tp,fp=fp,fn=fn,elapsed_seconds=duration,predictions_sha256=digest,
                completed_sha256=evaluator.sha(target/'completed.json'),exporter_sha256=exporter)


def pilot_details(pilot, job, reference):
    evidence=verify(pilot,job,reference)
    audit.require(evidence['predictions_sha256']==PILOT_SHA256
                  and (evidence['predictions'],evidence['tp'],evidence['fp'],evidence['fn'])==(594,559,35,204),
                  'A recuperação localizada difere do piloto aprovado.')
    return evidence


def import_pilot(pilot, out, job, reference):
    target=target_path(out,job)
    expected=pilot_details(pilot,job,reference)
    if target.exists():
        audit.require(verify(target,job,reference)==expected,'O piloto consolidado já existe e diverge.')
        return expected
    with tempfile.TemporaryDirectory(prefix='.pilot_',dir=out) as directory:
        staged=Path(directory)/'verified'
        staged.mkdir()
        for name in FILES:
            shutil.copy2(pilot/name,staged/name)
        audit.require(pilot_details(staged,job,reference)==expected,'A cópia do piloto diverge.')
        target=target_path(out,job)
        target.parent.mkdir(parents=True,exist_ok=True)
        audit.require(not target.exists(),'A saída do piloto apareceu durante a promoção.')
        staged.rename(target)
    return expected


@contextmanager
def exclusive_output(out):
    path=out/'.batch.lock'
    audit.require(path.resolve()==path and not path.is_symlink(),'Lock redirecionado.')
    with path.open('a+b') as lock:
        lock.seek(0)
        if sys.platform=='win32':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def scan(plan,args,pilot):
    out,reference=map(Path,(plan['output'],plan['reference']))
    rows, errors=[], []
    for job in plan['jobs']:
        meta=job['provenance']
        is_pilot=(job['run'],job['test'])==PILOT
        row={field:job[field] for field in ('run','test','seed','source','augmentation','images','reference_summary_sha256')}
        row.update({field:meta[field] for field in ('weights_sha256','manifest_sha256','test_sha256','matching_algorithm')})
        row.update(selected=selected(job,args),state='pendente',confidence=meta['validation_optimal_conf'])
        rows.append(row)
        try:
            target=target_path(out,job)
            if target.exists():
                detail=pilot_details(target,job,reference) if is_pilot else verify(target,job,reference)
                mark_verified(row,target,detail,'piloto aprovado' if is_pilot else 'auditor independente')
            elif is_pilot:
                pilot_details(pilot,job,reference)
                row['state']='piloto pronto para incorporar'
        except ERRORS as exc:
            record_error(errors,row,exc)
    return rows,errors


def mark_verified(row,target,detail,origin):
    row.update(**detail,state='verificado',origin=origin,predictions_path=str(target/FILES[0]),
               completed_path=str(target/FILES[1]),error='')


def record_error(errors,row,exc):
    row.update(state='erro',error=str(exc))
    errors.append(dict(run=row['run'],test=row['test'],error=str(exc),at=datetime.now(timezone.utc).isoformat()))


def persist(out, plan, rows, errors, start):
    counts={state:sum(row['state']==state for row in rows)
            for state in ('verificado','pendente','erro','piloto pronto para incorporar')}
    status=dict(total=len(rows),coverage=counts,selected=sum(r['selected'] for r in rows),
                pending_selected=sum(r['selected'] and r['state']!='verificado' for r in rows),
                elapsed_seconds=time.monotonic()-start,updated=datetime.now(timezone.utc).isoformat(),
                provenance={k:v for k,v in plan.items() if k!='jobs'})
    # Atomicidade por arquivo. A retomada usa os marcadores dos itens e recompõe os relatórios.
    with tempfile.TemporaryDirectory(prefix='.reports_',dir=out) as directory:
        staged=Path(directory)
        with (staged/'recovery_manifest.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        for name,contents in [('errors.json',errors),('recovery_status.json',status)]:
            (staged/name).write_text(json.dumps(contents,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        for name in ('recovery_manifest.csv','errors.json','recovery_status.json'):
            (staged/name).replace(out/name)


def show(rows):
    enabled=[row for row in rows if row['selected']]
    for row in enabled:
        print(f"{row['run']}/{row['test']}: {row['state']}" + (f" · {row['error']}" if row.get('error') else ''))
    print(f"{len(rows)} combinações · {sum(r['state']=='verificado' for r in rows)} verificadas · "
          f"{sum(r['state']=='pendente' for r in enabled)} pendentes selecionadas · "
          f"{sum(r['state']=='erro' for r in rows)} erros")


def execute(args,plan,pilot):
    out,reference=map(Path,(plan['output'],plan['reference']))
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    with exclusive_output(out):
        for name in ('errors.json','recovery_manifest.csv','recovery_status.json'):
            report=out/name
            audit.require(report.resolve()==report and not report.is_symlink(),f'Relatório redirecionado: {report}')
        rows,errors=scan(plan,args,pilot)
        has_conflicts=bool(errors)
        error_file=out/'errors.json'
        history=evaluator.read_json(error_file) if error_file.is_file() else []
        audit.require(isinstance(history,list),'Histórico de erros inválido.')
        errors=history+errors
        manifest=out/'recovery_manifest.csv'
        if manifest.is_file():
            previous={(r['run'],r['test']):r for r in audit.read_csv(manifest)}
            for row in rows:
                old=previous.get((row['run'],row['test']),{})
                if row.get('completed_sha256') and row['completed_sha256']==old.get('completed_sha256'):
                    row['action_seconds']=old.get('action_seconds','')
        persist(out,plan,rows,errors,start)
        if has_conflicts:
            return 1
        for job,row in zip(plan['jobs'],rows,strict=True):
            if (job['run'],job['test'])==PILOT and row['state']!='verificado':
                t=time.monotonic()
                try:
                    result=import_pilot(pilot,out,job,reference)
                    mark_verified(row,target_path(out,job),result,'piloto aprovado')
                except ERRORS as exc:
                    has_conflicts=True
                    record_error(errors,row,exc)
                finally:
                    row['action_seconds']=time.monotonic()-t
                    persist(out,plan,rows,errors,start)
                if has_conflicts:
                    return 1
        if args.run:
            for job,row in zip(plan['jobs'],rows,strict=True):
                if not row['selected'] or row['state']=='verificado':
                    continue
                t=time.monotonic()
                print(f"Recuperando {row['run']}/{row['test']}",flush=True)
                try:
                    # Valida também no staging antes que o exportador seja promovido.
                    recovery.recover_job(args,plan,job,verify=lambda path,task: verify(path,task,reference)['predictions_sha256'])
                    target=target_path(out,job)
                    mark_verified(row,target,verify(target,job,reference),'auditor independente')
                except ERRORS as exc:
                    has_conflicts=True
                    record_error(errors,row,exc)
                    print(f"ERRO {row['run']}/{row['test']}: {exc}",file=sys.stderr)
                finally:
                    row['action_seconds']=time.monotonic()-t
                    persist(out,plan,rows,errors,start)
        show(rows)
        return int(has_conflicts)


def main(argv=None):
    args=parser().parse_args(argv)
    root=args.root.resolve()
    pilot_root=(root/args.pilot_dir).resolve()
    protect_output(root,(root/args.output).resolve(),pilot_root)
    plan=catalog(args)
    pilot=pilot_root/PILOT[0]/PILOT[1]
    if args.run or args.import_pilot:
        return execute(args,plan,pilot)
    rows,errors=scan(plan,args,pilot)
    show(rows)
    print('Dry-run: nenhuma inferência iniciada e nenhuma saída consolidada gravada.')
    return int(bool(errors))


if __name__=='__main__':
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit(f'ERRO: {exc}')
