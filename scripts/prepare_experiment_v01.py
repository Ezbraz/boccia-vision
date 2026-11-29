"""Boccia Vision: fixed split v01, seed 42. Python standard library only."""
import argparse, csv, hashlib, json, math, os, random, shutil, tempfile, zipfile
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
GROUPS = {
 'real': {'court1':'val','hk_court1_trecho':'pool','local_p1_p2_same_match':'test_p1p2','paris2024_cristina_bc2':'test_real','sp2026_day06_pairs_teams':'pool','stephen_mcguire_bc4':'test_real'},
 'synthetic': {'blender_onlyBalls':'pool','lumion_court01':'pool','lumion_court02':'pool','lumion_court03':'test_blue','lumion_court04':'pool','lumion_court05':'pool','lumion_court06':'val','lumion_court07':'test_synthetic'}}
EXPECTED = {'pool':736,'val':125,'test_real':123,'test_p1p2':113,'test_synthetic':49,'test_blue':60}
TESTS = ['test_real','test_p1p2','test_synthetic','test_blue']
EXCEPTION = 'Court 03: appearance shift with shared geometry/layouts; not independent spatial OOD.'

def require(ok,msg):
 if not ok: raise ValueError(msg)
def read_csv(p):
 with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def read_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def key(r): return r['domain'],r['file_name']
def role(r): return GROUPS[r['domain']][r['group']]
def allowed(roles): return len(roles)<=1 or roles=={'pool','test_blue'}
def stratified(rows,n,rng):
 groups=defaultdict(list)
 for r in rows: groups[r['group']].append(r)
 quotas={g:n*len(v)/len(rows) for g,v in groups.items()}
 counts={g:math.floor(q) for g,q in quotas.items()}
 for g in sorted(groups,key=lambda g:(-(quotas[g]-counts[g]),g))[:n-sum(counts.values())]: counts[g]+=1
 return [r for g in sorted(groups) for r in rng.sample(sorted(groups[g],key=key),counts[g])]

def make_plan(rows,pairs,duplicates,report):
 require(report['statuses']=={'ok':1206} and not report['extras'] and report['blue_group_confirmed_by_user']=='lumion_court03','Run updated audit first')
 require(len(rows)==1206 and len({key(r) for r in rows})==1206 and all(r['status']=='ok' for r in rows),'Invalid audit rows')
 require(Counter(role(r) for r in rows)==EXPECTED,'Unexpected split group counts')
 require(not duplicates['file_sha256'] and not duplicates['pixel_sha256'],'Exact duplicates detected')
 for col in ['file_sha256','pixel_sha256']:
  require(all(r[col] for r in rows) and len({r[col] for r in rows})==len(rows),'Missing or duplicate '+col)
 lookup={key(r):r for r in rows}
 require(len(pairs)==report['cross_group_phash_candidates'],'Incomplete pHash CSV')
 require(len(duplicates['layout_sha256'])==report['identical_layout_groups'],'Incomplete layout report')
 for pair in pairs:
  a=lookup[(pair['domain_a'],pair['image_a'])]; b=lookup[(pair['domain_b'],pair['image_b'])]
  require(allowed({role(a),role(b)}),'Unresolved pHash overlap: '+str(pair))
 for g in duplicates['layout_sha256']:
  rr=[lookup[(x['domain'],x['file_name'])] for x in g['images']]
  require(allowed({role(r) for r in rr}),'Unresolved layout overlap: '+g['signature'])
 rng=random.Random(SEED); chosen={}; hybrid={}
 for domain in GROUPS:
  pool=[r for r in rows if r['domain']==domain and role(r)=='pool']
  chosen[domain]={key(r) for r in stratified(pool,240,rng)}
  hybrid[domain]={key(r) for r in stratified([r for r in pool if key(r) in chosen[domain]],120,rng)}
 out=[]
 for i,r in enumerate(sorted(rows,key=key),1):
  k=key(r); domain=r['domain']; dest=role(r)
  flags={m:int(k in chosen[m]) for m in GROUPS}
  flags['hybrid']=int(k in hybrid[domain]); flags['common']=int(dest!='pool')
  out.append({**r,'role':dest,'output_name':f'{domain}_{i:04d}'+Path(r['file_name']).suffix.lower(),'train_real':flags['real'],'train_synthetic':flags['synthetic'],'train_hybrid':flags['hybrid'],'split_seed':SEED,'blue_exception':EXCEPTION if dest=='test_blue' or r['reservation']=='holdout_overlap_review' else ''})
 require(all(sum(r['train_'+m] for r in out)==240 for m in ['real','synthetic','hybrid']),'Wrong train counts')
 require(sum(r['train_hybrid'] for r in out if r['domain']=='real')==120,'Wrong hybrid composition')
 return out

def write_manifest(path,plan):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(plan[0]));w.writeheader();w.writerows(plan)
def sha(p):
 with p.open('rb') as f:
  h=hashlib.sha256()
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  return h.hexdigest()
def labels_for(plan,archives):
 result={}
 for domain,zpath in archives.items():
  with zipfile.ZipFile(zpath) as z:
   names=z.namelist(); require(len(names)==len(set(names)),'Duplicate zip entries')
   for r in plan:
    if r['domain']!=domain:continue
    name='labels/'+Path(r['file_name']).stem+'.txt'
    lines=z.read(name).decode('utf-8-sig').splitlines(); lines=[l for l in lines if l.strip()]
    require(len(lines)==int(r['annotations']),'Wrong label count: '+name)
    parsed=[]
    for l in lines:
     t=l.split();require(len(t)==5 and t[0] in {'0','1','2'},'Invalid class or label: '+name)
     x,y,w,h=map(float,t[1:]);eps=1e-6
     require(all(math.isfinite(v) for v in (x,y,w,h)) and w>0 and h>0 and x-w/2>=-eps and y-h/2>=-eps and x+w/2<=1+eps and y+h/2<=1+eps,'Invalid bbox: '+name)
     parsed.append(t)
    result[key(r)]=parsed
 return result

def link_or_copy(src,dst):
 try:os.link(src,dst)
 except OSError:shutil.copy2(src,dst)

def materialize(root,output,plan,labels):
 require(not output.exists(),'Output exists; choose another --output (no overwrite)')
 output.parent.mkdir(parents=True,exist_ok=True)
 tmp=Path(tempfile.mkdtemp(prefix='.experiment_',dir=output.parent))
 try:
  write_manifest(tmp/'split_manifest.csv',plan)
  for mode in ['color','generic']:
   for subset in ['real','synthetic','hybrid']:
    base=tmp/mode/subset; final=output/mode/subset
    for r in plan:
     dest=r['role']
     if dest=='pool':
      if not r['train_'+subset]:continue
      dest='train'
     src=root/Path(r['path'].replace('\\','/')); name=r['output_name']
     idir=base/'images'/dest; ldir=base/'labels'/dest
     idir.mkdir(parents=True,exist_ok=True);ldir.mkdir(parents=True,exist_ok=True)
     link_or_copy(src,idir/name)
     lines=[' '.join(t if mode=='color' else ['0']+t[1:]) for t in labels[key(r)]]
     (ldir/(Path(name).stem+'.txt')).write_text('\n'.join(lines)+ ('\n' if lines else ''),encoding='utf-8')
    common='path: '+json.dumps(final.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\n'
    names='names: {0: blue_ball, 1: red_ball, 2: white_ball}\n' if mode=='color' else 'names: {0: ball}\n'
    (base/'data.yaml').write_text(common+names+'test: images/test_real\n',encoding='utf-8')
    for test in TESTS:
     (base/(test+'.yaml')).write_text(common+names+'test: images/'+test+'\n',encoding='utf-8')
  (tmp/'protocol.json').write_text(json.dumps({'seed':SEED,'blue_exception':EXCEPTION,'validation':'common mixed real/synthetic','limitations':'pHash is screening, not proof of independent provenance; Court06/Court07 independence from each other and Blender must be confirmed; real match provenance must be checked.','group_counts':dict(Counter(role(r) for r in plan))},indent=2),encoding='utf-8')
  tmp.rename(output)
 except BaseException:
  shutil.rmtree(tmp,ignore_errors=True);raise

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--output',type=Path,default=Path('data/processed/experiment_v01_seed42'));p.add_argument('--apply',action='store_true');p.add_argument('--confirm-provenance',action='store_true',help='Confirm independent real matches and Court06/07 vs each other and Blender; accept blue appearance exception.');args=p.parse_args()
 root=args.root.resolve();audit=root/'data/processed/audit_v01';raw=root/'data/roboflow';output=(root/args.output).resolve()
 plan=make_plan(read_csv(audit/'image_audit.csv'),read_csv(audit/'similarity_candidates.csv'),read_json(audit/'duplicate_groups.json'),read_json(audit/'audit_report.json'))
 labels=labels_for(plan,{'real':raw/'real_v01/real_v01_yolo26_labels.zip','synthetic':raw/'synthetic_v01/synthetic_v01_yolo26_labels.zip'})
 for r in plan:
  path=root/Path(r['path'].replace('\\','/'));require(path.is_file() and sha(path)==r['file_sha256'],'Missing/changed image: '+str(path))
 summary={m:dict(Counter(r['group'] for r in plan if r['train_'+m])) for m in ['real','synthetic','hybrid']}
 print(json.dumps({'train_by_group':summary,'common':dict(Counter(r['role'] for r in plan if r['role']!='pool')),'blue_exception':EXCEPTION},indent=2))
 if not args.apply:print('Dry run OK. No files changed.');return
 require(args.confirm_provenance,'Confirm provenance before applying')
 materialize(root,output,plan,labels);print('Created:',output)
if __name__=='__main__':main()
