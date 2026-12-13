#!/usr/bin/env python3
"""Prepare Generic Hybrid Full V02; default read-only preflight.
Requires existing V01 integrity auditor and V02 audit reports. Never overwrites
V01 or existing output; uses independent copies, not hard links. No training.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, shutil, subprocess, sys, tempfile, zipfile
from collections import Counter
from pathlib import Path

from audit_boccia_v02 import REFERENCE_SHA, EXPECTED, BLUE_NOTE, safe_path
from download_datasets_v02 import SNAPSHOTS, validate_local, guard_path, sha

AUDIT_HASHES = {
    'audit_report.json':'4cc6595e5367c6ce7f5699c8e4df81da7f3b4f131504c316cf8e16b7ae4e061f',
    'duplicate_groups.json':'ca8650f2a068cb205b4cf012fdea738000dcf9bcd84fce01ede86e726f4f2515',
    'holdout_review.csv':'b38a50352fe6ec3f2b92f88e8b309d543a267ffceea0dfabdf0213127cdb53b5',
    'image_audit.csv':'a1a403132db4861301fa04346e3e242dd657e09d74a5304df1835ce689f18ade',
    'provenance_review.csv':'aaf17f8437abdc557da68a81348b07da0470f864fc7cb84a550cddbeb52f9c2c',
    'similarity_candidates.csv':'96e26d8ef560489ac704b75a5ce7250480eabdef63a5449fae457ab6f24ef65e',
    'source_groups_contact_sheet.png':'5b05d48775aa2e8e1d7734e9f4aea97b2f2a5c9a9ef77ddf255b7a0b9e5fd4c8',
}
COUNTS = {'train':914, **{k:v for k,v in EXPECTED.items() if k!='pool'}}
POLICIES = {'historical_blue_exception_review':318,'training_similarity_review':60}
TESTS = ('test_real','test_p1p2','test_synthetic','test_blue')
DECISION = {
    'date':'2026-12-01',
    'user_provenance_confirmation': {
        'real':'Sim, são partidas diferentes.',
        'synthetic':'Sim, possuem novos layouts independentes.'},
    'policy':'Retain training-only similarities; no individual visual adjudication claimed.',
    'blue_exception':BLUE_NOTE,
    'new_holdout_overlap_candidates':0,
    'pair_policy_counts':POLICIES,
    'excluded_images':0,
    'approved_training_images':914,
    'reference_manifest_sha256':REFERENCE_SHA,
    'audit_report_hashes':AUDIT_HASHES,
    'limitations':['pHash/layout screening and user provenance are not proof of independence.',
                   'Test Blue is appearance shift, not independent spatial OOD.',
                   'V01 labels checked against current archives, not historical independent label hashes.']}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def read_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def write_json(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bytes_sha(data): return hashlib.sha256(data).hexdigest()

def read_audit(audit,ref):
    for name,h in AUDIT_HASHES.items():
        require((audit/name).is_file() and sha(audit/name)==h,f'Reviewed audit artifact changed: {name}')
    require(sha(ref)==REFERENCE_SHA,'Historical reference manifest changed')
    report=read_json(audit/'audit_report.json')
    require(report['reference_sha256']==REFERENCE_SHA and report['frozen_roles']==EXPECTED and report['phash_threshold']==6 and report['phash_bits']==63,'Audit protocol mismatch')
    require(report['candidate_pool']==914 and report['new_images_with_holdout_review']==0 and report['candidate_pairs_by_policy']==POLICIES,'Audit decisions no longer match')
    require(report['duplicate_groups']=={'file_sha256':0,'pixel_sha256':0,'layout_sha256':49},'Duplicate report changed')
    rows=read_csv(audit/'image_audit.csv'); old=read_csv(ref)
    require(len(rows)==1384 and len({r['record_id'] for r in rows})==1384,'Audit inventory mismatch')
    require(all(r['status']=='ok' for r in rows),'Invalid audited image')
    require(Counter(r['role'] for r in rows)=={**EXPECTED,'candidate_v02':178},'Role counts mismatch')
    require(len(old)==1206,'Historical inventory mismatch')
    oldmap={(r['domain'],r['file_name']):r for r in old}
    for r in rows:
        if r['version']=='v01':
            refrow=oldmap.pop((r['domain'],r['file_name']))
            require(all(r[k]==v for k,v in refrow.items()),'V01 row mismatch: '+r['file_name'])
        else:
            require(r['version']=='v02' and r['role']=='candidate_v02','Unexpected V02 record')
            name=r['file_name']; key=r['domain']+'_v02'
            require(name in SNAPSHOTS[key]['images'] and r['path'].replace('\\','/')==f'data/roboflow/{key}/{name}','Unexpected V02 image path')
    require(not oldmap,'Missing V01 audit records')
    require(Counter((r['domain'],r['version']) for r in rows if r['role'] in ('pool','candidate_v02'))=={('real','v01'):476,('synthetic','v01'):260,('real','v02'):64,('synthetic','v02'):114},'Training composition changed')
    pairs=read_csv(audit/'similarity_candidates.csv')
    require(len(pairs)==378 and len({p['pair_id'] for p in pairs})==378 and Counter(p['review_policy'] for p in pairs)==POLICIES,'Pair review mismatch')
    return rows,pairs

def label_tokens(data,expected,name):
    rows=[l.split() for l in data.decode('utf-8-sig').splitlines() if l.strip()]
    require(len(rows)==expected,f'Label count mismatch: {name}')
    for t in rows:
        require(len(t)==5 and t[0] in {'0','1','2'},f'Invalid label: {name}')
        x,y,w,h=map(float,t[1:]);e=1e-6
        require(all(math.isfinite(v) for v in (x,y,w,h)) and w>0 and h>0 and x-w/2>=-e and y-h/2>=-e and x+w/2<=1+e and y+h/2<=1+e,f'Invalid box: {name}')
    return rows

def generic_bytes(rows):
    return ('\n'.join(' '.join(['0']+t[1:]) for t in rows)+ ('\n' if rows else '')).encode('utf-8')

def make_plan(root,rows):
    raw=root/'data/roboflow'; oldbase=root/'data/processed/experiment_v01_seed42/generic/hybrid'
    labels={}; archive_hashes={}
    for version in ('v01','v02'):
        for domain in ('real','synthetic'):
            folder=f'{domain}_{version}'
            zpath=raw/folder/f'{folder}_yolo26_labels.zip'
            archive_hashes[folder]=sha(zpath)
            with zipfile.ZipFile(zpath) as z:
                require(len(z.namelist())==len(set(z.namelist())),'Duplicate ZIP entries: '+folder)
                for r in rows:
                    if r['domain']!=domain or r['version']!=version:continue
                    entry='labels/'+Path(r['file_name']).stem+'.txt'
                    tokens=label_tokens(z.read(entry),int(r['annotations']),entry)
                    labels[r['record_id']]=generic_bytes(tokens)
    plan=[]; names=set()
    for r in rows:
        train=r['role'] in ('pool','candidate_v02'); split='train' if train else r['role']
        name=r['output_name'] if r['version']=='v01' else r['file_name']
        require(Path(name).name==name and name not in names,'Unsafe or duplicate output name: '+name);names.add(name)
        source=safe_path(root,r['path']); require(source.is_file() and sha(source)==r['file_sha256'],'Audited image changed: '+str(source))
        lab=labels[r['record_id']]
        if not train:
            # Exact image and label bytes from the original Generic Hybrid holdout.
            source=oldbase/'images'/split/name; lp=oldbase/'labels'/split/(Path(name).stem+'.txt')
            require(sha(source)==r['file_sha256'],'Frozen holdout image changed: '+name)
            exact=lp.read_bytes(); require(exact.split()==lab.split(),'Frozen holdout label differs from source archive: '+name);lab=exact
        plan.append(dict(record_id=r['record_id'],version=r['version'],domain=r['domain'],group=r['group'],batch=r['batch'],original_name=r['file_name'],source_path=source.relative_to(root).as_posix(),split=split,output_name=name,image_sha256=r['file_sha256'],label_sha256=bytes_sha(lab),annotations=int(r['annotations']),review_flags=r['review_flags'],label_bytes=lab))
    require(Counter(r['split'] for r in plan)==COUNTS,'Final split counts mismatch')
    require(len({Path(r['output_name']).stem for r in plan})==1384,'Duplicate label stems')
    return plan,archive_hashes

def publish(root,output,plan,pairs,archives):
    guard_path(root,output);require(not output.exists(),'Output already exists; no overwrite')
    tmp=Path(tempfile.mkdtemp(prefix='.experiment_v02_full_',dir=output.parent))
    try:
        base=tmp/'generic/hybrid_full';final=output/'generic/hybrid_full'
        for split in COUNTS:
            for kind in ('images','labels'):(base/kind/split).mkdir(parents=True)
        for r in plan:
            dest=base/'images'/r['split']/r['output_name'];label=base/'labels'/r['split']/(dest.stem+'.txt')
            shutil.copy2(safe_path(root,r['source_path']),dest)
            label.write_bytes(r['label_bytes'])
            require(sha(dest)==r['image_sha256'] and sha(label)==r['label_sha256'],'Copied bytes mismatch: '+dest.name)
        common='path: '+json.dumps(final.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\nnames: {0: ball}\n'
        (base/'data.yaml').write_text(common+'test: images/test_real\n',encoding='utf-8')
        for t in TESTS:(base/(t+'.yaml')).write_text(common+'test: images/'+t+'\n',encoding='utf-8')
        write_csv(tmp/'split_manifest.csv',[{k:v for k,v in r.items() if k!='label_bytes'} for r in plan])
        write_csv(tmp/'pair_review_decisions.csv',[{**p,'decision':'retain_training_only' if p['review_policy']=='training_similarity_review' else 'retain_historical_blue_exception','notes':'Group-policy decision; not individual visual review.'} for p in pairs])
        write_json(tmp/'review_decisions.json',DECISION)
        write_json(tmp/'protocol.json',{'mode':'generic','source':'hybrid_full','split_seed':42,'selection':'all eligible; no random subsampling','counts':COUNTS,'train_by_domain':{'real':540,'synthetic':374},'reference_manifest_sha256':REFERENCE_SHA,'split_manifest_sha256':sha(tmp/'split_manifest.csv'),'source_label_archive_sha256':archives,'blue_exception':BLUE_NOTE,'copy_policy':'independent copies','limitations':DECISION['limitations']})
        require(not output.exists(),'Output appeared during preparation');tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);g=p.add_mutually_exclusive_group();g.add_argument('--dry-run',action='store_true');g.add_argument('--apply',action='store_true');a=p.parse_args()
    root=a.root.resolve();processed=root/'data/processed';out=processed/'experiment_v02_full_seed42'
    guard_path(root,out);require(not out.exists(),'Output already exists; no overwrite')
    rows,pairs=read_audit(processed/'audit_v02',root/'experiments/v01/boccia_v01_split_seed42.csv')
    print('Reviewed audit hashes and 378 pair-policy decisions verified.',flush=True)
    subprocess.run([sys.executable,str(root/'scripts/audit_v01_integrity.py'),'--root',str(root)],check=True)
    for name in SNAPSHOTS:validate_local(name,root/'data/roboflow'/name)
    plan,archives=make_plan(root,rows)
    print(json.dumps({'counts':COUNTS,'train_by_domain':{'real':540,'synthetic':374},'annotations_by_split':{s:sum(r['annotations'] for r in plan if r['split']==s) for s in COUNTS},'destination':str(out)},indent=2),flush=True)
    if not a.apply:print('DRY RUN OK: no data or reports written.');return
    publish(root,out,plan,pairs,archives)
    print('PASS: created Generic Hybrid Full V02; V01 not modified:',out)

if __name__=='__main__':
    try:main()
    except Exception as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
