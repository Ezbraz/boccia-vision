#!/usr/bin/env python3
"""Boccia Vision: selecao e ZIP das figuras Generic V01, sem regeneracao.
Execute na raiz do repositorio. Python 3.10+, somente biblioteca padrao.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

FINAL_RUN = '20261201T142522_927499Z'
FORMATS = {'.pdf': 3, '.png': 2, '.svg': 1, '.tiff': 2, '.tif': 2, '.jpg': 1, '.jpeg': 1}
# Cada grupo de expressoes deve ter pelo menos uma correspondencia.
# Os nomes sao criterios de busca, nao nomes de arquivos confirmados.
FIGURES = [
 ('01', 'Comparacao_visual_datasets', [('dataset|amostra|sample|dominio|domain',), ('mosaic|montage|contact.sheet|example|visual|overview|grid',)], ['real','synthetic','hybrid']),
 ('02', 'Distribuicao_tamanho_bolas', [('size|tamanho|area|bbox|diameter',), ('distribution|distribuicao|histogram|histograma|density|ecdf',)], ['dataset','gt','size']),
 ('03', 'Heatmap_mAP50_95', [('heatmap|heat.map|matrix',), ('map50.95|map.50.95|map5095',)], ['generic','test','independent']),
 ('04', 'Heatmap_F1_operacional', [('heatmap|heat.map|matrix',), ('f1',)], ['operational','operacional','optimal','peak','test']),
 ('05', 'Hybrid_P1P2_Augmentation_ON_OFF', [('p1p2|p1.p2',), ('paired|paread|augmentation|aug.delta|on.off',)], ['hybrid','f1','paired','seed']),
 ('06', 'Recall_por_tamanho', [('recall',), ('size|tamanho|small|bin|diameter',)], ['hybrid','p1p2','operational','size']),
 ('07', 'Erro_localizacao_vs_Recall', [('localization|localisation|localizacao|center.error|centroid|spatial',), ('recall',)], ['tradeoff','normalized','p1p2','operational']),
 ('08', 'Comparacao_qualitativa_predicoes', [('qualitative|qualitativ|prediction|predicao|predictions|pred',), ('comparison|comparacao|mosaic|montage|panel|grid|side.by.side',)], ['real','synthetic','hybrid','test']),
 ('09', 'Generalizacao_Test_Blue', [('test.blue|blue',), ('generalization|generalizacao|performance|comparison|f1|map|recall|gap',)], ['generalization','f1','operational']),
 ('10', 'Limite_deteccoes_divergencias_mAP', [('max.det|detection.limit|cap|limite|divergence|divergencia|discrepancy',), ('map|audit|auditoria|limit|cap|det',)], ['map','max_det','audit']),
]

def normalize(s):
    return unicodedata.normalize('NFKD', str(s)).encode('ascii','ignore').decode().lower().replace('\\','/')

def inside(p, root):
    return p.is_relative_to(root)

def relative(p, root):
    return p.relative_to(root).as_posix() if inside(p,root) else str(p)

def collect(root, roots):
    """Agrupa formatos alternativos da mesma figura; nunca mistura execucoes."""
    groups = {}
    for base in roots:
        if not base.is_dir():
            print(f'AVISO: pasta ausente: {base}')
            continue
        for p in base.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in FORMATS: continue
            p = p.resolve()
            if not inside(p,root): continue
            name = normalize(relative(p,root))
            if re.search(r'(^|[/_])color([/_]|$)', name): continue
            key = p.with_suffix('')
            groups.setdefault(key,set()).add(p)
    return [max(v,key=lambda p:(FORMATS[p.suffix.lower()], p.suffix.lower()=='.png',p.name)) for v in groups.values()]

def rank(paths, root, spec):
    _, _, required, bonuses = spec
    out = []
    for p in paths:
        rel = normalize(relative(p,root)); short = normalize('/'.join(p.parts[-4:]))
        if not all(any(re.search(pat,rel) for pat in group) for group in required): continue
        score = 10*sum(bool(re.search(pat,short)) for group in required for pat in group)
        score += 3*sum(b in rel for b in bonuses)
        score += 2*('generic' in rel)
        # A ultima execucao e preferida apenas para as representacoes 04 e 05.
        if FINAL_RUN.lower() in rel and re.search(r'/(04_augmentation|05_generalization)/',rel): score += 8
        # Nao prioriza resultados por semente individual em graficos consolidados.
        if re.search(r'seed[_-]?\d+',short): score -= 4
        out.append((score,p))
    return [p for _,p in sorted(out,key=lambda x:(-x[0],relative(x[1],root)))]

def manual_path(value,root):
    p = Path(value.strip().strip('"').strip("'"))
    p = (root/p).resolve() if not p.is_absolute() else p.resolve()
    if not inside(p,root) or not p.is_file() or p.suffix.lower() not in FORMATS:
        raise ValueError('Informe um arquivo de figura existente dentro do repositorio.')
    if re.search(r'(^|[/_])color([/_]|$)',normalize(relative(p,root))):
        raise ValueError('Arquivo do modo Color; este pacote e Generic V01.')
    return p

def select(spec,candidates,root,used,limit):
    num,title,_,_=spec
    candidates=[p for p in candidates if p.with_suffix('') not in used]
    offset=0
    while True:
        page=candidates[offset:offset+limit]
        print(f'\nFIGURA {num} - {title} ({len(candidates)} candidatas)')
        for i,p in enumerate(page,offset+1): print(f'  {i:3} | {relative(p,root)}')
        print('Digite o numero, um caminho manual, n (mais), v (voltar), ou p (pular).')
        value=input('Escolha: ').strip()
        if value.lower()=='p': return None
        if value.lower()=='n':
            if offset+limit<len(candidates): offset+=limit
            else: print('Nao ha mais candidatas.')
            continue
        if value.lower()=='v': offset=max(0,offset-limit); continue
        try:
            if value.isdigit():
                idx=int(value)-1
                if not 0<=idx<len(candidates): raise ValueError('Numero invalido.')
                p=candidates[idx]
            else: p=manual_path(value,root)
            if p.with_suffix('') in used: raise ValueError('Figura ja selecionada para outro item.')
            return p
        except ValueError as exc: print(exc)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--scan',type=Path,nargs='+',help='Pastas de busca relativas a raiz ou absolutas. Padrao: pastas de analise em runs/.')
    ap.add_argument('--output',type=Path,default=Path('runs/presentation_v01/Boccia_Vision_Generic_V01_Figuras_Impressao.zip'))
    ap.add_argument('--limit',type=int,default=8,help='Candidatas por pagina.')
    ap.add_argument('--dry-run',action='store_true',help='Somente lista candidatas, sem criar arquivos.')
    args=ap.parse_args(); root=args.root.resolve()
    if args.limit<1: ap.error('--limit precisa ser positivo')
    if not (root/'runs').is_dir() and not args.scan: ap.error('Execute na raiz do boccia-vision ou informe --root / --scan.')
    roots=[(root/p).resolve() for p in args.scan] if args.scan else sorted(p for p in (root/'runs').iterdir() if p.is_dir() and re.search(r'analysis|representation|representacao|qualitative|dataset|characterization',p.name,re.I))
    # Busca adicional, controlada pelo usuario, pode incluir uma pasta de predicoes.
    print('Pastas de busca:'); [print(' ',relative(p,root)) for p in roots]
    paths=collect(root,roots); print(f'\n{len(paths)} figuras distintas por caminho/base encontradas.')
    selected=[]; missing=[]; used=set()
    for spec in FIGURES:
        num,title,_,_=spec; candidates=rank(paths,root,spec)
        if args.dry_run:
            print(f'\n{num} - {title}: {len(candidates)} candidatas')
            for p in candidates[:args.limit]: print(' ',relative(p,root))
            continue
        p=select(spec,candidates,root,used,args.limit)
        if p is None: missing.append((num,title)); continue
        used.add(p.with_suffix('')); selected.append((num,title,p))
    if args.dry_run: return 0
    print(f'\nSelecionadas: {len(selected)}/10. Pendentes: {len(missing)}.')
    for num,title in missing: print(f'  PENDENTE {num} - {title}')
    for num,title,p in selected: print(f'  {num} | {relative(p,root)}')
    if not selected: print('Nenhuma figura selecionada; ZIP nao criado.'); return 1
    if input('Confirmar criacao do ZIP? [s/N] ').strip().lower()!='s': return 1
    out=(root/args.output).resolve()
    if missing: out=out.with_name(out.stem+'_PARCIAL'+out.suffix)
    if out.exists(): raise SystemExit(f'ZIP ja existe (nao sobrescrito): {out}. Use --output com outro nome.')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+'.tmp')
    rows=[]
    try:
        with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for num,title,p in selected:
                name=f'{num}_{title}{p.suffix.lower()}'
                data=p.read_bytes(); z.writestr('figuras/'+name,data)
                rows.append([num,title,name,relative(p,root),len(data),hashlib.sha256(data).hexdigest(),'selecionada'])
            for num,title in missing: rows.append([num,title,'','','','','pendente'])
            manifest=io.StringIO(); w=csv.writer(manifest,delimiter=';'); w.writerow(['figura','descricao','arquivo_zip','origem','bytes','sha256','status']); w.writerows(sorted(rows))
            z.writestr('manifesto.csv',manifest.getvalue().encode('utf-8-sig'))
            z.writestr('LEIA-ME.txt',('Boccia Vision - Generic V01\n'
                f'Figuras selecionadas: {len(selected)}/10\n'
                'Arquivos originais, sem redimensionamento ou recompressao de imagem.\n'
                'Imprimir em cores; preservar proporcao e margens.\n'
                'PDF vetorial quando disponivel; PNG original nos demais casos preferenciais.\n'
                'Para SVG, confirme suporte da grafica. Verifique nitidez no tamanho de impressao.\n'
                'A numeracao corresponde a selecao da apresentacao, nao as sete representacoes.\n'
                'Confira o manifesto e o conteudo visual antes da impressao.\n').encode('utf-8'))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise RuntimeError('Falha de integridade no ZIP.')
        tmp.rename(out)
    except BaseException:
        tmp.unlink(missing_ok=True); raise
    print(f'\nZIP criado: {out}'); return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (KeyboardInterrupt,EOFError): sys.exit('\nCancelado; nenhuma selecao foi exportada.')
