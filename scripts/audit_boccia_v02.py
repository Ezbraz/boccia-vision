#!/usr/bin/env python3
"""Audit the Hybrid Full V02 candidate pool against the frozen V01 manifest.

Requires the original audit_boccia_v01.py and download_datasets_v02.py in scripts/,
plus Pillow/numpy. Writes reports only to a new audit_v02 directory. No splits,
no exclusions, no changes to data or training runs. Run from repository root.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from audit_boccia_v01 import phash, digest, IMAGE_EXTS, NAMES
from download_datasets_v02 import SNAPSHOTS, validate_local, sha

REFERENCE_SHA = 'bae97a7124b928d527b4d2be450ae88195dcd56d830d431e2aaee41021cd1609'
EXPECTED = {'pool':736,'val':125,'test_real':123,'test_p1p2':113,'test_synthetic':49,'test_blue':60}
BLUE_NOTE = 'V01 Test Blue shares geometry/layouts with the original pool; appearance-shift test, not independent spatial OOD. New V02 overlaps require review; no automatic extension of exception.'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, columns):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def safe_path(root, value):
    p = Path(value.replace('\\','/'))
    require(not p.is_absolute() and '..' not in p.parts and not p.drive, f'Unsafe path: {value}')
    result = root / p
    require(result.resolve().is_relative_to(root), f'Path escapes root: {value}')
    return result


def load_v01(root):
    ref = root/'experiments/v01/boccia_v01_split_seed42.csv'
    proc = root/'data/processed/experiment_v01_seed42/split_manifest.csv'
    for p in (ref, proc):
        require(p.is_file() and sha(p)==REFERENCE_SHA, f'Frozen manifest mismatch: {p}')
    rows = read_csv(ref)
    require(len(rows)==1206 and Counter(r['role'] for r in rows)==EXPECTED, 'Unexpected V01 roles/counts')
    require(len({(r['domain'],r['file_name']) for r in rows})==1206, 'Duplicate manifest keys')
    require(Counter(r['domain'] for r in rows if r['role']=='pool')=={'real':476,'synthetic':260}, 'Unexpected V01 pool')
    for col in ('file_sha256','pixel_sha256'):
        require(len({r[col] for r in rows})==1206, 'Nonunique V01 '+col)
    for r in rows:
        require(r['status']=='ok' and r['split_seed']=='42', 'Invalid V01 audit record')
        for col in ('file_sha256','pixel_sha256','layout_sha256'):
            require(re.fullmatch('[0-9a-f]{64}',r[col]), 'Invalid V01 hash')
        require(re.fullmatch('[0-9a-f]{16}',r['phash']) and int(r['phash'],16)<2**63, 'Invalid V01 pHash')
        p = safe_path(root,r['path'])
        require(p.resolve().is_relative_to((root/'data/roboflow'/ (r['domain']+'_v01')).resolve()), 'V01 source outside expected folder')
        require(p.is_file() and sha(p)==r['file_sha256'], f'V01 image differs from historical hash: {p}')
        r.update(version='v01', batch='', record_id='v01:'+r['domain']+':'+r['file_name'])
    print('V01: 1206 original images matching historical hashes; frozen roles verified.', flush=True)
    return rows


def new_group(domain,name):
    if domain=='real':
        m=re.fullmatch(r'real_v02_(match01_redfloor|match02_beigebrownfloor)_\d+\.png',name)
        require(m, f'Unknown real provenance group: {name}')
        return 'real_v02_'+m[1], ''
    m=re.fullmatch(r'synthetic_v02_(gym0[678])_(batch0[1-4](?:_menor)?|free)(?:_\d+|_free)?\.png',name)
    require(m, f'Unknown synthetic provenance group: {name}')
    return 'synthetic_v02_'+m[1],m[2]


def load_v02(root,domain):
    key=domain+'_v02'; base=root/'data/roboflow'/key; spec=SNAPSHOTS[key]
    validate_local(key,base)
    data=read_json(base/spec['coco']); cats={c['id']:c['name'] for c in data['categories']}
    images={i['id']:i for i in data['images']}; boxes=defaultdict(list)
    require(len(images)==spec['count'] and len({a['id'] for a in data['annotations']})==spec['annotations'], 'Duplicate V02 IDs')
    for a in data['annotations']:
        require(a['image_id'] in images and cats.get(a['category_id']) in NAMES, 'Invalid V02 annotation reference')
        boxes[a['image_id']].append((cats[a['category_id']],*a['bbox']))
    out=[]
    for i in sorted(images.values(),key=lambda i:i['file_name']):
        name=i['file_name']; group,batch=new_group(domain,name); p=base/name
        with Image.open(p) as raw:
            raw.load(); rgb=raw.convert('RGB')
            require(rgb.size==(i['width'],i['height']) and raw.getexif().get(274,1)==1, f'Dimensions/orientation mismatch: {name}')
            pixel=digest(f'{rgb.width}x{rgb.height}:RGB:'.encode()+rgb.tobytes()); percept=f'{phash(rgb):016x}'
        layout=digest(json.dumps([i['width'],i['height'],sorted(boxes[i['id']])],separators=(',',':')).encode())
        out.append(dict(record_id='v02:'+domain+':'+name,version='v02',domain=domain,file_name=name,path=p.relative_to(root).as_posix(),group=group,batch=batch,source_group=group,original_name=i.get('extra',{}).get('name',''),annotations=len(boxes[i['id']]),coco_width=i['width'],coco_height=i['height'],actual_width=i['width'],actual_height=i['height'],file_sha256=sha(p),pixel_sha256=pixel,phash=percept,layout_sha256=layout,status='ok',role='candidate_v02'))
    require(Counter(r['group'] for r in out)==spec['groups'], f'Unexpected groups {key}')
    return out


PAIR_COLUMNS=['pair_id','scope','reason','hamming_distance','same_group','same_batch','review_policy','decision','notes'] + [f'{k}_{s}' for s in ('a','b') for k in ('record_id','version','domain','group','batch','role','file_name','path')]


def compare(records,threshold):
    pairs=[]; stats=Counter(); comparisons=Counter()
    for a,b in itertools.combinations(records,2):
        # Include every V02-involving pair and all V01-pool vs frozen holdout pairs.
        if a['version']==b['version']=='v01':
            if (a['role']=='pool')==(b['role']=='pool'): continue
            scope='v01_pool_vs_holdout'
        elif a['version']==b['version']=='v02': scope='v02_vs_v02'
        else:
            old=a if a['version']=='v01' else b
            scope='v02_vs_v01_pool' if old['role']=='pool' else 'v02_vs_v01_holdout'
        comparisons[scope]+=1
        same_group=(a['version'],a['domain'],a['group'])==(b['version'],b['domain'],b['group'])
        same_batch=same_group and a['batch']==b['batch'] and bool(a['batch'])
        dist=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
        reasons=[col for col in ('file_sha256','pixel_sha256','layout_sha256') if a[col]==b[col]]
        # Keep original cross-group pHash criterion; compare within synthetic gym across batches as well.
        if dist<=threshold and (not same_group or (a['domain']=='synthetic' and a['batch']!=b['batch'])):
            reasons.append('phash')
        if not reasons: continue
        exact=any(x in reasons for x in ('file_sha256','pixel_sha256'))
        if scope=='v01_pool_vs_holdout':
            held=a if a['role']!='pool' else b
            policy='historical_blue_exception_review' if held['role']=='test_blue' and not exact else 'holdout_review_required'
        elif scope=='v02_vs_v01_holdout': policy='holdout_review_required'
        elif exact: policy='training_duplicate_review'
        elif same_group and (a['domain']=='real' or same_batch): policy='within_group_layout_review'
        else: policy='training_similarity_review'
        pair=dict(scope=scope,reason=';'.join(reasons),hamming_distance=dist,same_group=same_group,same_batch=same_batch,review_policy=policy,decision='',notes='')
        for s,r in (('a',a),('b',b)):
            for k in ('record_id','version','domain','group','batch','role','file_name','path'): pair[k+'_'+s]=r[k]
        pairs.append(pair); stats[scope]+=1
    pairs.sort(key=lambda p:(p['scope'],p['hamming_distance'],p['record_id_a'],p['record_id_b']))
    for i,p in enumerate(pairs,1):p['pair_id']=f'P{i:06d}'
    return pairs,dict(comparisons),dict(stats)


def contact_sheet(root, records, out):
    grouped=defaultdict(list)
    for r in records: grouped[(r['version'],r['group'])].append(r)
    canvas=Image.new('RGB',(1200,205*len(grouped)+10),'#f5f5f5'); d=ImageDraw.Draw(canvas)
    for j,((version,group),rs) in enumerate(sorted(grouped.items())):
        y=j*205; d.text((10,y+5),f'{version} | {group} | {len(rs)} images | {rs[0]["role"]}',fill='#111111')
        for col,k in enumerate(sorted({0,len(rs)//2,len(rs)-1})):
            r=rs[k]; x=col*400+10
            with Image.open(safe_path(root,r['path'])) as im:
                thumb=ImageOps.contain(im.convert('RGB'),(380,155));canvas.paste(thumb,(x,y+25))
            d.text((x,y+185),Path(r['file_name']).name,fill='#111111')
    canvas.save(out/'source_groups_contact_sheet.png')


def run(root,threshold):
    output=root/'data/processed/audit_v02'; require(not output.exists(),f'Output exists; preserve reports or rename directory first: {output}')
    require(output.parent.is_dir() and output.parent.resolve()==output.parent, 'Unexpected processed directory or redirect')
    old=load_v01(root); new=load_v02(root,'real')+load_v02(root,'synthetic'); records=old+new
    require(len(records)==1384 and len({r['record_id'] for r in records})==1384,'Wrong inventory')
    pairs,comparisons,counts=compare(records,threshold)
    by_id=defaultdict(set); hard=defaultdict(set)
    for p in pairs:
        for s in ('a','b'):
            rid=p['record_id_'+s]; by_id[rid].add(p['review_policy'])
            if p['review_policy']=='holdout_review_required': hard[rid].add(p['pair_id'])
    for r in records:
        r['review_flags']=';'.join(sorted(by_id[r['record_id']]))
        r['holdout_review_pairs']=len(hard[r['record_id']])
        r['eligibility']='frozen_holdout' if r['role'] not in ('pool','candidate_v02') else 'pending_review'
    provenance=[]
    for (domain,group),rs in itertools.groupby(sorted(new,key=lambda r:(r['domain'],r['group'])),key=lambda r:(r['domain'],r['group'])):
        rs=list(rs); provenance.append(dict(domain=domain,group=group,images=len(rs),question='Confirm distinct match/video from V01 holdouts' if domain=='real' else 'Confirm scene/layout generation independent of V01 holdouts; inspect batch relationships',decision='',evidence=''))
    dup={}
    for key in ('file_sha256','pixel_sha256','layout_sha256'):
        groups=defaultdict(list)
        for r in records: groups[r[key]].append(r['record_id'])
        dup[key]=[dict(signature=h,records=ids) for h,ids in groups.items() if len(ids)>1]
    report={'reference_sha256':REFERENCE_SHA,'images_total':len(records),'v01':len(old),'v02':len(new),'frozen_roles':EXPECTED,'candidate_pool':914,'candidate_pool_by_domain':{'real':540,'synthetic':374},'phash_bits':63,'phash_threshold':threshold,'pair_comparisons':comparisons,'candidate_pairs_by_scope':counts,'candidate_pairs_by_policy':dict(Counter(p['review_policy'] for p in pairs)),'duplicate_groups':{k:len(v) for k,v in dup.items()},'new_images_with_holdout_review':sum(bool(hard[r['record_id']]) for r in new),'new_images_with_any_flag':sum(bool(by_id[r['record_id']]) for r in new),'blue_exception':BLUE_NOTE,'split_created':False,'approved_training_images':None,'provenance_confirmed':False,'notes':['Historical V01 file bytes rehashed; historical pixel/pHash/layout reused from verified manifest.','Layout signature is exact COCO geometry and class signature, not visual identity; pHash is a screening heuristic.','Same-group pHash alone is not flagged except across synthetic batches; exact byte/pixel/layout duplicates always grouped across all images.','Manual provenance and review decisions are required before dataset preparation.']}
    tmp=Path(tempfile.mkdtemp(prefix='.audit_v02_',dir=output.parent))
    try:
        columns=list(dict.fromkeys(k for r in records for k in r))
        write_csv(tmp/'image_audit.csv',records,columns)
        write_csv(tmp/'similarity_candidates.csv',pairs,PAIR_COLUMNS)
        write_csv(tmp/'holdout_review.csv',[p for p in pairs if p['scope'] in ('v02_vs_v01_holdout','v01_pool_vs_holdout')],PAIR_COLUMNS)
        write_csv(tmp/'provenance_review.csv',provenance,['domain','group','images','question','decision','evidence'])
        (tmp/'duplicate_groups.json').write_text(json.dumps(dup,indent=2),encoding='utf-8')
        (tmp/'audit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        contact_sheet(root,records,tmp)
        require(not output.exists(),'Output appeared during audit')
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise
    print(json.dumps(report,indent=2)); print(f'AUDIT COMPLETE (review pending): {output}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--phash-threshold',type=int,default=6)
    a=p.parse_args()
    if not 0<=a.phash_threshold<=63:p.error('Threshold must be 0–63')
    try: run(a.root.resolve(),a.phash_threshold)
    except Exception as exc: print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
