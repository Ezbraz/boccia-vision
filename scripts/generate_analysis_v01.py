#!/usr/bin/env python3
"""Boccia Vision v01: descriptive analysis, reproducible figures and tables.
Run from repository root: python scripts/generate_analysis_v01.py --help
Dependencies: pandas, numpy, matplotlib. Does not run inference or training.
"""
from __future__ import annotations
import argparse
import itertools
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SOURCES = ['real', 'synthetic', 'hybrid']
AUGS = ['off', 'on']
MODES = ['generic', 'color']
SEEDS = [42, 123, 2026, 13, 18]
TESTS = ['test_real', 'test_p1p2', 'test_synthetic', 'test_blue']
METRICS = {'precision':'Precision', 'recall':'Recall', 'map50':'mAP@50', 'map50_95':'mAP@50–95'}
COLORS = {'real':'#0072B2', 'synthetic':'#D55E00', 'hybrid':'#009E73'}
KEY = ['mode', 'source', 'augmentation', 'seed', 'evaluation']
VAL_COLS = {'precision_at_peak':'precision', 'recall_at_peak':'recall', 'map50_at_peak':'map50', 'map50_95_peak':'map50_95'}
TEST_COLS = {'metrics/precision(B)':'precision', 'metrics/recall(B)':'recall', 'metrics/mAP50(B)':'map50', 'metrics/mAP50-95(B)':'map50_95'}
RUN_RE = re.compile(r'^(generic|color)_(real|synthetic|hybrid)_aug_(off|on)_seed(\d+)$', re.I)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none',
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})

def warn(msg):
    print('AVISO: '+str(msg), file=sys.stderr)

def read_csv(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    return df

def normalize(path, validation, scale):
    df = read_csv(path)
    aliases = VAL_COLS if validation else TEST_COLS
    df = df.rename(columns={k:v for k,v in aliases.items() if k in df and v not in df})
    if not validation and 'evaluation' not in df and 'test' in df:
        df = df.rename(columns={'test':'evaluation'})
    if validation:
        df['evaluation'] = 'validation'
    required = KEY + list(METRICS)
    missing = set(required)-set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}; found {list(df.columns)}')
    for c in ['mode','source','augmentation','evaluation']:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df['augmentation'] = df['augmentation'].replace({'true':'on','false':'off','1':'on','0':'off','aug_on':'on','aug_off':'off'})
    seed = pd.to_numeric(df['seed'], errors='raise')
    if seed.isna().any() or not (seed % 1 == 0).all():
        raise ValueError(f'{path}: seeds must be integers')
    df['seed'] = seed.astype(int)
    for c in METRICS:
        df[c] = pd.to_numeric(df[c], errors='raise') / (100 if scale == 'percent' else 1)
        if not df[c].dropna().between(0,1).all():
            raise ValueError(f'{path}: {c} outside [0,1]. Check --input-scale.')
    valid = df['mode'].isin(MODES) & df['source'].isin(SOURCES) & df['augmentation'].isin(AUGS)
    if not valid.all():
        raise ValueError(f'{path}: unknown experiment identity:\n{df.loc[~valid, KEY]}')
    df['input_file'] = str(path)
    return df

def load_data(args):
    frames = []
    for path, val in [(args.validation, True), (args.tests, False)]:
        if path is None or not path.is_file():
            warn(f'CSV not found: {path}; this evaluation will be missing')
            continue
        frames.append(normalize(path, val, args.input_scale))
    if not frames:
        raise ValueError('No input CSV files found.')
    df = pd.concat(frames, ignore_index=True)
    if df.duplicated(KEY).any():
        raise ValueError('Duplicate experiment/evaluation rows. Resolve before analysis:\n'+
                         df.loc[df.duplicated(KEY, keep=False),KEY].to_string(index=False))
    extra = sorted(set(df.seed)-set(args.seeds))
    if extra:
        warn(f'Ignoring unrequested seeds: {extra}')
    df = df[df.seed.isin(args.seeds)].copy()
    if df.empty: raise ValueError('No rows match requested seeds.')
    return df

def save(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['png','svg']:
        fig.savefig(path.with_suffix('.'+ext), dpi=dpi, bbox_inches='tight')
    plt.close(fig)

def labels():
    return [(s,a) for s in SOURCES for a in AUGS]

def values(df,s,a,m):
    return df.loc[(df.source==s)&(df.augmentation==a),m].dropna().to_numpy()*100

def points(ax, x, vals, color):
    if len(vals):
        ax.scatter(x+np.linspace(-.10,.10,len(vals)) if len(vals)>1 else [x], vals,
                   s=27, color=color, edgecolor='white', linewidth=.5, zorder=4)

def comparison(df, mode, evaluation, metric, out, dpi):
    groups=labels(); fig,ax=plt.subplots(figsize=(9,4.7))
    for i,(s,a) in enumerate(groups):
        v=values(df,s,a,metric)
        if not len(v): continue
        sd=np.std(v,ddof=1) if len(v)>1 else None
        ax.bar(i,np.mean(v),width=.68,color=COLORS[s],alpha=.80 if a=='on' else .35,
               edgecolor=COLORS[s],yerr=sd,capsize=4,hatch='//' if a=='off' else None)
        points(ax,i,v,'#222222')
        ax.text(i, 1.015, f'n={len(v)}', transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
    ax.set_xticks(range(6),[f'{s.title()}\n{a.upper()}' for s,a in groups]); ax.set_ylim(0, max(100,ax.get_ylim()[1]))
    ax.set_ylabel(METRICS[metric]+' (%)'); ax.set_title(f'{mode.title()} | {evaluation} — mean ± sample SD',pad=24)
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    save(fig,out/'mean_sd'/metric,dpi)
    fig,ax=plt.subplots(figsize=(9,4.7))
    for i,(s,a) in enumerate(groups):
        v=values(df,s,a,metric)
        if len(v)>=2:
            bp=ax.boxplot([v],positions=[i],widths=.48,patch_artist=True,showfliers=False,
                          medianprops={'color':'#222222'},manage_ticks=False)
            bp['boxes'][0].set_facecolor(COLORS[s]); bp['boxes'][0].set_alpha(.30)
        points(ax,i,v,COLORS[s])
    ax.set_xticks(range(6),[f'{s.title()}\n{a.upper()}' for s,a in groups]); ax.set_xlim(-.6,5.6); ax.set_ylim(0,100)
    ax.set_ylabel(METRICS[metric]+' (%)'); ax.set_title(f'{mode.title()} | {evaluation} — individual seeds and boxplots')
    ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    save(fig,out/'boxplots'/metric,dpi)

def heatmap(df,mode,evaluations,metric,out,dpi):
    groups=labels(); matrix=np.full((6,len(evaluations)),np.nan); counts=np.zeros_like(matrix,int)
    for i,(s,a) in enumerate(groups):
        for j,e in enumerate(evaluations):
            v=values(df[df.evaluation==e],s,a,metric)
            if len(v): matrix[i,j]=v.mean(); counts[i,j]=len(v)
    fig,ax=plt.subplots(figsize=(max(7,1.6*len(evaluations)),5.1))
    cmap=plt.colormaps['viridis'].copy(); cmap.set_bad('#eeeeee')
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap=cmap,aspect='auto')
    for i,j in itertools.product(range(6),range(len(evaluations))):
        v=matrix[i,j]; ax.text(j,i,'—' if np.isnan(v) else f'{v:.1f}\n(n={counts[i,j]})',ha='center',va='center',
                                color='black' if np.isnan(v) or v>55 else 'white',fontsize=9)
    ax.set_xticks(range(len(evaluations)),[e.replace('test_','') for e in evaluations],rotation=25,ha='right')
    ax.set_yticks(range(6),[f'{s.title()} / {a.upper()}' for s,a in groups]); ax.set_title(f'{mode.title()} — {METRICS[metric]} across evaluations')
    fig.colorbar(im,ax=ax,label=METRICS[metric]+' (%)',shrink=.85)
    save(fig,out/'heatmaps'/metric,dpi)

def paired(df, metric, mode,evaluation,out,dpi):
    fig,ax=plt.subplots(figsize=(7,4.4)); plotted=False
    for i,s in enumerate(SOURCES):
        pivot=df[df.source==s].pivot(index='seed',columns='augmentation',values=metric)
        if not set(AUGS).issubset(pivot.columns): continue
        delta=(pivot['on']-pivot['off']).dropna().to_numpy()*100
        if not len(delta): continue
        plotted=True; points(ax,i,delta,COLORS[s]); ax.plot([i-.17,i+.17],[delta.mean()]*2,color='#222222',lw=2)
        ax.text(i,1.015,f'n={len(delta)}',ha='center',transform=ax.get_xaxis_transform(),fontsize=8)
    if not plotted: plt.close(fig); return
    ax.axhline(0,color='#777777',ls='--',lw=1); ax.set_xlim(-.5,2.5)
    ax.set_xticks(range(3),[s.title() for s in SOURCES]); ax.set_ylabel('ON − OFF (percentage points)')
    ax.set_title(f'{mode.title()} | {evaluation} — {METRICS[metric]} augmentation effect',pad=20)
    ax.grid(axis='y',alpha=.18); save(fig,out/'augmentation_delta'/metric,dpi)

def curves(runs, seeds, out,dpi):
    entries=[]
    for path in sorted(runs.rglob('results.csv')):
        match=RUN_RE.fullmatch(path.parent.name)
        if not match: continue
        mode,source,aug,seed=match.groups(); seed=int(seed)
        if seed not in seeds: continue
        if any(e[:4]==(mode.lower(),source.lower(),aug.lower(),seed) for e in entries):
            raise ValueError(f'Duplicate training curve identity: {path}')
        d=read_csv(path)
        if 'epoch' not in d: warn(f'No epoch in {path}'); continue
        entries.append((mode.lower(),source.lower(),aug.lower(),seed,d))
    columns={**TEST_COLS, 'train/box_loss':'train_box_loss','val/box_loss':'val_box_loss',
             'train/cls_loss':'train_cls_loss','val/cls_loss':'val_cls_loss',
             'train/dfl_loss':'train_dfl_loss','val/dfl_loss':'val_dfl_loss'}
    for mode in MODES:
        for col,metric in columns.items():
            usable=[e for e in entries if e[0]==mode and col in e[4]]
            if not usable: continue
            fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
            for row,a in enumerate(AUGS):
                for j,s in enumerate(SOURCES):
                    ax=axes[row,j]; ax.set_title(f'{s.title()} / {a.upper()}',fontsize=10)
                    for _,_,_,seed,d in [e for e in usable if e[1:3]==(s,a)]:
                        ax.plot(d['epoch'],d[col]*(100 if metric in METRICS else 1),label=str(seed),lw=1.2,alpha=.85)
                    if ax.lines: ax.legend(fontsize=7,loc='best',ncol=2)
                    else: ax.text(.5,.5,'No data',transform=ax.transAxes,ha='center')
                    ax.grid(alpha=.16); ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            fig.supxlabel('Epoch'); fig.supylabel(METRICS.get(metric,metric.replace('_',' '))+(' (%)' if metric in METRICS else ''))
            fig.suptitle(f'{mode.title()} — individual learning curves (no extrapolation)',fontweight='bold'); fig.tight_layout()
            save(fig,out/mode/'learning_curves'/metric,dpi)
    return len(entries)

def markdown_table(df,path):
    def fmt(x): return '—' if pd.isna(x) else str(x).replace('|','\\|').replace('\n',' ')
    with path.open('w',encoding='utf-8') as f:
        f.write('| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n')
        for row in df.itertuples(index=False,name=None): f.write('| '+' | '.join(map(fmt,row))+' |\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir',type=Path,default=Path('runs/experiment_v01'))
    p.add_argument('--validation',type=Path,help='Validation summary CSV (default: runs-dir/summary_validation.csv)')
    p.add_argument('--tests',type=Path,help='Independent tests CSV (default: runs-dir/summary_tests_cpu.csv; fallback summary_tests.csv)')
    p.add_argument('--output',type=Path,default=Path('runs/analysis_v01'))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--input-scale',choices=['fraction','percent'],default='fraction',help='Explicit input metric units, no automatic guessing')
    p.add_argument('--dpi',type=int,default=300)
    p.add_argument('--skip-curves',action='store_true')
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds): p.error('--seeds must be unique')
    args.validation=args.validation or args.runs_dir/'summary_validation.csv'
    if args.tests is None:
        cpu=args.runs_dir/'summary_tests_cpu.csv'; args.tests=cpu if cpu.exists() else args.runs_dir/'summary_tests.csv'
    df=load_data(args)
    # Fresh subdirectory per invocation avoids stale figures from a previous partial run.
    from datetime import datetime, timezone
    out=args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    tables=out/'tables'; tables.mkdir(parents=True)
    df.to_csv(tables/'normalized_results.csv',index=False)
    evals=['validation']+TESTS+sorted(set(df.evaluation)-{'validation',*TESTS})
    group=['mode','evaluation','source','augmentation']
    long=df.melt(id_vars=KEY,value_vars=list(METRICS),var_name='metric',value_name='value')
    stats=long.groupby(group+['metric'],sort=False)['value'].agg(n='count',mean='mean',sd='std',median='median',minimum='min',maximum='max').reset_index()
    for c in ['mean','sd','median','minimum','maximum']: stats[c]*=100
    stats.to_csv(tables/'descriptive_statistics_percent.csv',index=False,float_format='%.6f')
    pretty=stats.copy(); pretty['mean_sd']=[('—' if n==0 else f'{m:.2f}' if n==1 else f'{m:.2f} ± {sd:.2f}') for n,m,sd in zip(pretty.n,pretty['mean'],pretty.sd)]
    pretty['display']=pretty['mean_sd']+' (n='+pretty.n.astype(str)+')'
    for mode in MODES:
        for e in evals:
            subset=pretty[(pretty['mode']==mode)&(pretty.evaluation==e)]
            if subset.empty: continue
            table=subset.pivot(index=['source','augmentation'],columns='metric',values='display').reindex(pd.MultiIndex.from_tuples(labels(),names=['source','augmentation'])).reindex(columns=list(METRICS)).reset_index()
            table.columns.name=None; table.to_csv(tables/f'{mode}_{e}.csv',index=False); markdown_table(table,tables/f'{mode}_{e}.md')
    expected=pd.DataFrame(itertools.product(MODES,SOURCES,AUGS,args.seeds,evals),columns=KEY)
    coverage=expected.merge(df[KEY+list(METRICS)],on=KEY,how='left',indicator=True)
    coverage['status']=np.where(coverage['_merge']=='left_only','missing',np.where(coverage[list(METRICS)].notna().all(axis=1),'complete','partial_metrics'))
    coverage.drop(columns='_merge').to_csv(tables/'coverage.csv',index=False)
    pairs=long.pivot(index=['mode','evaluation','source','seed','metric'],columns='augmentation',values='value').reindex(columns=AUGS).reset_index()
    pairs=pairs.dropna(subset=AUGS).copy(); pairs['delta_pp']=(pairs['on']-pairs['off'])*100
    pairs.to_csv(tables/'paired_augmentation_by_seed.csv',index=False)
    pairs.groupby(['mode','evaluation','source','metric'])['delta_pp'].agg(n='count',mean_pp='mean',sd_pp='std',median_pp='median').reset_index().to_csv(tables/'paired_augmentation_summary.csv',index=False)
    for mode in MODES:
        md=df[df['mode']==mode]
        if md.empty: continue
        for metric in METRICS:
            heatmap(md,mode,evals,metric,out/mode,args.dpi)
            for e in evals:
                ed=md[md.evaluation==e]
                if ed[metric].notna().any():
                    comparison(ed,mode,e,metric,out/mode/e,args.dpi)
                    paired(ed,metric,mode,e,out/mode/e,args.dpi)
    curve_count=0 if args.skip_curves else curves(args.runs_dir,args.seeds,out,args.dpi)
    config={'validation':str(args.validation),'tests':str(args.tests),'seeds':args.seeds,'input_scale':args.input_scale,'dpi':args.dpi,'rows':len(df),'coverage':coverage.status.value_counts().to_dict(),'learning_curve_runs':curve_count,'units':'normalized_results: fractions; descriptive tables and figures: percent; deltas: percentage points','validation_definition':'metrics at peak validation mAP50-95, not independent test','sd':'sample standard deviation (ddof=1); undefined for n=1','python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__}
    (out/'analysis_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Output: {out}\nCoverage: {config["coverage"]}\nTraining curves: {curve_count}')

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,pd.errors.ParserError) as exc: sys.exit(f'ERROR: {exc}')
