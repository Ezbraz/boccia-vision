#!/usr/bin/env python3
"""Planeja ou exporta previsões Generic verificadas, em uma árvore separada."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import audit_confidence_independent_v01 as audit
    from . import evaluate_experiment_cpu as evaluator
else:
    import audit_confidence_independent_v01 as audit
    import evaluate_experiment_cpu as evaluator

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FILES = ('completed.json', 'per_image.csv', 'matched_detections.csv')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--reference', type=Path, default=Path('runs/confidence_audit_independent_v01_greedy'))
    p.add_argument('--output', type=Path, default=Path('runs/predictions_recovery_v01'))
    p.add_argument('--validation-csv', type=Path, default=Path('runs/confidence_audit_v01/validation_thresholds_generic_v01.csv'))
    p.add_argument('--test-summary', type=Path, default=Path('runs/evaluation_cpu_v01/summary_tests_cpu.csv'))
    p.add_argument('--seeds', nargs='+', type=int, choices=audit.SEEDS, help='Padrão: seed 42.')
    p.add_argument('--models', nargs='+', help='IDs Generic explícitos, em vez de --seeds.')
    p.add_argument('--tests', nargs='+', choices=audit.TESTS, default=audit.TESTS)
    p.add_argument('--plan-file', type=Path, help='Salva o plano em um novo JSON, inclusive no dry-run.')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Somente valida e planeja. Comportamento padrão.')
    mode.add_argument('--run', action='store_true', help='Autoriza inferência para as combinações selecionadas.')
    return p


def checked_target(target, job):
    """Valida o marcador e os bytes de um item antes de retomá-lo ou publicá-lo."""
    marker = evaluator.read_json(target/'completed.json')
    provenance = marker['provenance']
    audit.require(all(provenance.get(k)==v for k,v in job['provenance'].items()),
                  f'Proveniência recuperada diverge: {target}')
    audit.require(marker['prediction_reference_sha256']==job['reference_sha256'],
                  f'Referência recuperada diverge: {target}')
    audit.require(marker['predictions_sha256']==evaluator.sha(target/'predictions.csv'),
                  f'Hash das previsões diverge: {target}')
    return marker['predictions_sha256']


def selected_jobs(models, seeds):
    candidates = [
        ('generic', source, aug, seed)
        for seed in audit.SEEDS for source in audit.SOURCES for aug in ('off', 'on')
    ]
    by_name = {evaluator.name(job): job for job in candidates}
    audit.require(not models or set(models) <= set(by_name), 'ID Generic inválido.')
    return [(name, job) for name, job in by_name.items()
            if (name in models if models else job[3] in (seeds or [42]))]


def build_plan(args, *, verify_existing=True):
    root=args.root.resolve()
    reference=(root/args.reference).resolve()
    out=(root/args.output).resolve()
    validation_csv=(root/args.validation_csv).resolve()
    test_summary=(root/args.test_summary).resolve()
    runs=root/'runs/experiment_v01'
    materialized=root/'data/processed/experiment_v01_seed42'
    audit.require(not (out.is_relative_to(reference) or reference.is_relative_to(out)
                       or out.is_relative_to(runs) or out.is_relative_to(root/'data')),
                  'Use uma saída separada das auditorias, dos treinamentos e dos datasets.')
    audit.require(not out.exists() or out.is_dir(),'A saída existente precisa ser uma pasta.')
    manifest=materialized/'split_manifest.csv'
    mh=evaluator.sha(manifest)
    splits=evaluator.load_manifest(manifest)
    thresholds=audit.load_thresholds([validation_csv])
    prior=audit.load_test_summary(test_summary)
    config=evaluator.read_json(reference/'audit_config.json')
    audit.require(config.get('matching_algorithm')==audit.MATCHING_ALGORITHM,'Auditoria de referência não corrigida.')
    val_hash,cpu_hash=evaluator.sha(validation_csv),evaluator.sha(test_summary)
    audit.require(val_hash in config.get('validation_csv_hashes',{}).values()
                  and cpu_hash==config.get('test_summary_sha256'),'Hashes dos resumos divergem da auditoria.')
    audit.require(not (args.models and args.seeds),'Escolha --models ou --seeds.')
    for selection in (args.models or [],args.seeds or [],args.tests):
        audit.require(len(selection)==len(set(selection)),'Seletor contém duplicatas.')
    chosen=selected_jobs(args.models,args.seeds)
    jobs, verified = [], {}
    for name,job in chosen:
        _,source,aug,seed=job
        run=runs/name
        meta,completed=evaluator.check_run(run,job,mh)
        wh=evaluator.sha(run/'weights/best.pt')
        vr=thresholds[name]
        audit.require(vr['weights_sha256']==wh and vr['manifest_sha256']==mh,'Limiar incompatível com os pesos.')
        audit.require(meta['ultralytics']==audit.VERSION and int(meta['train_args']['imgsz'])==960
                      and int(meta['train_args']['batch'])==2,f'Configuração de treino incompatível: {name}')
        for test in args.tests:
            if (source,test) not in verified:
                verified[source,test]=evaluator.verify_test(materialized/'generic'/source,test,splits[test],'generic')[0]
            fp=verified[source,test]
            original=reference/name/test
            marker=evaluator.read_json(original/'completed.json')
            old=marker['provenance']
            row=prior[name,test]
            evidence=dict(run=name,test=test,weights_sha256=wh,manifest_sha256=mh,test_sha256=fp,
                          validation_fingerprint=vr['validation_fingerprint'],validation_optimal_conf=float(vr['optimal_conf']),
                          validation_device=vr['device'],ultralytics=audit.VERSION,torch=meta['torch'],
                          threads=config['threads'],matching_algorithm=audit.MATCHING_ALGORITHM,protocol='independent_generic_v1')
            audit.require(all(old.get(k)==v for k,v in evidence.items()),f'Proveniência de referência diverge: {original}')
            audit.require(all(row[k]==evidence[k] for k in ('weights_sha256','manifest_sha256','test_sha256'))
                          and int(row['epochs_completed'])==int(completed['epochs_completed'])
                          and int(row['images'])==len(splits[test]),f'Resumo CPU diverge: {name}/{test}')
            audit.require(all((original/f).is_file() for f in audit.OUTPUTS),'Arquivos de referência ausentes.')
            job_record=dict(run=name,test=test,seed=seed,source=source,augmentation=aug,images=len(splits[test]),
                            provenance=evidence,reference_sha256={f:evaluator.sha(original/f) for f in REFERENCE_FILES},
                            reference_summary_sha256=evaluator.sha(original/'summary_confidence.csv'))
            target=out/name/test
            job_record['state'] = 'pendente'
            if verify_existing and target.exists():
                checked_target(target, job_record)
                job_record['state'] = 'verificado'
            jobs.append(job_record)
    return dict(reference=str(reference),output=str(out),manifest_sha256=mh,
                reference_config_sha256=evaluator.sha(reference/'audit_config.json'),
                validation_csv=str(validation_csv),validation_sha256=val_hash,test_summary=str(test_summary),
                test_summary_sha256=cpu_hash,exporter_sha256=evaluator.sha(ROOT/'scripts/audit_confidence_independent_v01.py'),
                jobs=jobs)


def recover_job(args, plan, job, verify=checked_target):
    out=Path(plan['output'])
    target=out/job['run']/job['test']
    if target.exists():
        return 'reutilizado', verify(target,job)
    with tempfile.TemporaryDirectory(prefix='.working_',dir=out) as tmp:
        stage=Path(tmp)/'audit'
        subprocess.run([
            sys.executable,str(ROOT/'scripts/audit_confidence_independent_v01.py'),
            '--root',str(args.root.resolve()),'--validation-csv',plan['validation_csv'],
            '--test-summary',plan['test_summary'],'--seeds',str(job['seed']),
            '--sources',job['source'],'--augmentation',job['augmentation'],
            '--tests',job['test'],'--threads',str(job['provenance']['threads']),
            '--export-predictions-reference',plan['reference'],'--no-plots',
            '--output',str(stage),'--run',
        ],check=True)
        staged=stage/job['run']/job['test']
        digest=verify(staged,job)
        published=Path(tmp)/'verified'
        published.mkdir()
        for file in ('predictions.csv','completed.json'):
            (staged/file).rename(published/file)
        target.parent.mkdir(parents=True,exist_ok=True)
        audit.require(not target.exists(),f'Saída apareceu durante a execução: {target}')
        published.rename(target)
    return 'publicado', digest


def execute(args, plan):
    out=Path(plan['output'])
    out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    with (out/f'recovery_{stamp}.jsonl').open('x',encoding='utf-8') as log:
        log.write(json.dumps({'event':'plan',**plan},ensure_ascii=False)+'\n')
        log.flush()
        for job in plan['jobs']:
            event=dict(run=job['run'],test=job['test'])
            try:
                status, digest = recover_job(args, plan, job)
                log.write(json.dumps(dict(**event,status=status,predictions_sha256=digest),ensure_ascii=False)+'\n')
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                log.write(json.dumps(dict(**event,status='erro',error=str(exc)),ensure_ascii=False)+'\n')
                raise
            finally:
                log.flush()


def main(argv=None):
    args=parser().parse_args(argv)
    plan=build_plan(args)
    if args.plan_file:
        path=args.root/args.plan_file
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as stream:
            json.dump(plan,stream,indent=2,ensure_ascii=False)
    for job in plan['jobs']:
        print(f'{job["run"]}/{job["test"]}: {job["state"]} · {job["images"]} imagens')
    print(f'{len(plan["jobs"])} combinações · saída {plan["output"]}')
    if args.run:
        execute(args,plan)
    else:
        print('Dry-run: nenhuma inferência iniciada.')
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError,KeyError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f'ERRO: {exc}')
