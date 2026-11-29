#!/usr/bin/env python3
"""Read-only audit of local Boccia Vision real_v01 and synthetic_v01.
Dependencies: Pillow and numpy. No images are moved or modified; no splits assigned.
Outputs are reports, candidate pairs and a contact sheet for checking court colors.
"""
import argparse, csv, hashlib, itertools, json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

IMAGE_EXTS={'.jpg','.jpeg','.png','.webp','.bmp'}
NAMES={'blue_ball','red_ball','white_ball'}

def write_csv(path, rows, columns):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows(rows)

def real_group(i):
    g=i.get('source_group','')
    if g=='sao_paulo_train':return 'sp2026_day06_pairs_teams'
    if g=='cristina':return 'paris2024_cristina_bc2'
    if g=='stephen':return 'stephen_mcguire_bc4'
    if g.startswith('hk'):return 'hk_court1_trecho'
    if g.startswith('court'):return 'court1'
    if g.startswith(('p1p2','p2')):return 'local_p1_p2_same_match'
    return 'UNIDENTIFIED_REVIEW'

# DCT-II, low-frequency perceptual hash, 63 AC bits; thresholds are review heuristics.
N=32
D=np.cos(np.pi*(np.arange(N)[None,:]+0.5)*np.arange(N)[:,None]/N)*np.sqrt(2/N)
D[0,:]/=np.sqrt(2)

def phash(rgb):
    a=np.asarray(rgb.convert('L').resize((N,N),Image.Resampling.LANCZOS),dtype=float)
    co=(D@a@D.T)[:8,:8].ravel()[1:]
    bits=co>np.median(co)
    return int(''.join('1' if v else '0' for v in bits),2)

def digest(data):return hashlib.sha256(data).hexdigest()

def load_records(coco, root, domain):
    data=json.loads(coco.read_text(encoding='utf-8-sig'))
    cats={c['id']:c['name'] for c in data['categories']}
    imgs={i['id']:i for i in data['images']}
    if len(imgs)!=len(data['images']):raise ValueError(f'Duplicate image IDs: {coco}')
    if len({a['id'] for a in data['annotations']})!=len(data['annotations']):raise ValueError(f'Duplicate annotation IDs: {coco}')
    boxes=defaultdict(list)
    for a in data['annotations']:
        if a['image_id'] not in imgs or cats.get(a['category_id']) not in NAMES:raise ValueError(f'Broken annotation reference: {a["id"]} in {coco}')
        boxes[a['image_id']].append((cats[a['category_id']],*a['bbox']))
    records=[]
    for i in sorted(imgs.values(),key=lambda x:x['file_name']):
        p=Path(i['file_name'])
        if p.is_absolute() or '..' in p.parts:raise ValueError(f'Unsafe image path: {p}')
        # Real COCO refers to root filenames; local download stored them under images/.
        options=[root/p]
        if domain=='real':options.insert(0,root/'images'/p)
        existing=[v for v in options if v.is_file()]
        file=existing[0] if existing else options[0]
        group=real_group(i) if domain=='real' else i.get('source_group','UNIDENTIFIED_REVIEW')
        layout=digest(json.dumps([i['width'],i['height'],sorted(boxes[i['id']])],separators=(',',':')).encode())
        rec={'domain':domain,'file_name':i['file_name'],'path':str(file),'group':group,'source_group':i.get('source_group',''),'original_name':i.get('extra',{}).get('name',''),'annotations':len(boxes[i['id']]),'coco_width':i['width'],'coco_height':i['height'],'layout_sha256':layout,'file_sha256':'','pixel_sha256':'','phash':'','status':'ok','reservation':'test_real_ood' if group=='local_p1_p2_same_match' else 'pending'}
        if len(existing)>1:rec['status']='ambiguous_path'
        elif not existing:rec['status']='missing'
        else:
            try:
                rec['file_sha256']=digest(file.read_bytes())
                with Image.open(file) as raw:
                    raw.load(); rgb=raw.convert('RGB')
                    rec['actual_width'],rec['actual_height']=rgb.size
                    rec['pixel_sha256']=digest(f'{rgb.width}x{rgb.height}:RGB:'.encode()+rgb.tobytes())
                    rec['phash']=f'{phash(rgb):016x}'
                    if rgb.size!=(i['width'],i['height']):rec['status']='dimension_mismatch'
                    if raw.getexif().get(274,1)!=1:rec['status']='exif_orientation_review'
            except Exception as e:rec['status']='unreadable';rec['error']=str(e)
        records.append(rec)
    return records

def groups(records,key):
    m=defaultdict(list)
    for r in records:
        if r.get(key):m[r[key]].append(r)
    return [{'signature':h,'images':[{'domain':r['domain'],'group':r['group'],'file_name':r['file_name']} for r in rs]} for h,rs in m.items() if len(rs)>1]

def contact_sheet(records,out):
    g=defaultdict(list)
    for r in records:
        if r['domain']=='synthetic' and r['status']=='ok':g[r['group']].append(r)
    if not g:return
    canvas=Image.new('RGB',(960,190*len(g)+24),'#f5f5f5');d=ImageDraw.Draw(canvas)
    for row,(group,rs) in enumerate(sorted(g.items())):
        y=row*190;d.text((8,y+5),f'{group} | {len(rs)} images',fill='#111111')
        choices=[rs[k] for k in sorted(set([0,len(rs)//2,len(rs)-1]))]
        for col,r in enumerate(choices):
            with Image.open(r['path']) as im:
                thumb=ImageOps.contain(im.convert('RGB'),(304,145)); canvas.paste(thumb,(col*320+8,y+24))
            d.text((col*320+8,y+172),Path(r['file_name']).name,fill='#111111')
    canvas.save(out/'synthetic_courts_contact_sheet.png')

def run(real,synth,out,blue_group,threshold):
    out.mkdir(parents=True,exist_ok=True)
    records=load_records(real/'real_v01_merged_annotations_v3_root.coco.json',real,'real')+load_records(synth/'synthetic_v01_merged_annotations.coco.json',synth,'synthetic')
    group_counts=Counter((r['domain'],r['group']) for r in records)
    if blue_group:
        if group_counts.get(('synthetic',blue_group))!=60:raise ValueError('Blue group must match a known 60-image synthetic group; inspect contact sheet first.')
        for r in records:
            if r['domain']=='synthetic' and r['group']==blue_group:r['reservation']='test_synthetic_ood'
    # Exact layout groups are annotation evidence, not proof of shared scene or duplicated image.
    repeated={k:groups(records,k) for k in ['file_sha256','pixel_sha256','layout_sha256']}
    exact_layouts={g['signature'] for g in repeated['layout_sha256'] if len({(i['domain'],i['group']) for i in g['images']})>1}
    reserved_layouts={r['layout_sha256'] for r in records if r['reservation'].startswith('test_')}
    reserved_bytes={r['file_sha256'] for r in records if r['reservation'].startswith('test_') and r['file_sha256']}
    reserved_pixels={r['pixel_sha256'] for r in records if r['reservation'].startswith('test_') and r['pixel_sha256']}
    for r in records:
        r['cross_group_layout_review']=r['layout_sha256'] in exact_layouts
        if r['reservation']=='pending' and (r['layout_sha256'] in reserved_layouts or r['file_sha256'] in reserved_bytes or r['pixel_sha256'] in reserved_pixels):r['reservation']='holdout_overlap_review'
    candidates=[]; good=[r for r in records if r['phash']]
    for a,b in itertools.combinations(good,2):
        if (a['domain'],a['group'])==(b['domain'],b['group']):continue
        dist=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
        if dist<=threshold:
            candidates.append({'domain_a':a['domain'],'group_a':a['group'],'image_a':a['file_name'],'reservation_a':a['reservation'],'domain_b':b['domain'],'group_b':b['group'],'image_b':b['file_name'],'reservation_b':b['reservation'],'hamming_distance':dist})
    candidates.sort(key=lambda r:(r['hamming_distance'],r['image_a'],r['image_b']))
    known={Path(r['path']).resolve() for r in records}
    extras=[]
    for root in (real,synth):
        extras.extend(str(f) for f in root.rglob('*') if f.is_file() and f.suffix.lower() in IMAGE_EXTS and f.resolve() not in known)
    columns=['domain','file_name','path','group','source_group','original_name','annotations','coco_width','coco_height','actual_width','actual_height','layout_sha256','file_sha256','pixel_sha256','phash','status','reservation','cross_group_layout_review','error']
    write_csv(out/'image_audit.csv',records,columns)
    write_csv(out/'similarity_candidates.csv',candidates,['domain_a','group_a','image_a','reservation_a','domain_b','group_b','image_b','reservation_b','hamming_distance'])
    (out/'duplicate_groups.json').write_text(json.dumps(repeated,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'image_count':len(records),'counts_by_domain':dict(Counter(r['domain'] for r in records)),'counts_by_group':{f'{d}/{g}':n for (d,g),n in sorted(group_counts.items())},'statuses':dict(Counter(r['status'] for r in records)),'reservation_counts':dict(Counter(r['reservation'] for r in records)),'blue_group_confirmed_by_user':blue_group,'exact_file_duplicate_groups':len(repeated['file_sha256']),'exact_pixel_duplicate_groups':len(repeated['pixel_sha256']),'identical_layout_groups':len(repeated['layout_sha256']),'phash_threshold':threshold,'cross_group_phash_candidates':len(candidates),'extras':extras,'split_created':False,'notes':['pHash is a screening heuristic; manually verify pairs, source video and rendering provenance.','Groups derived from export metadata do not establish that separate source files are independent matches/scenes.','Holdout_overlap_review must not enter train/val before adjudication. Cross-group pHash pairs require manual review.','No split is approved by this script.']}
    (out/'audit_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    contact_sheet(records,out)
    print(json.dumps({k:v for k,v in report.items() if k!='extras'},ensure_ascii=False,indent=2));print(f'Extra images: {len(extras)}. Reports: {out}')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--real',type=Path,default=Path('data/roboflow/real_v01'));p.add_argument('--synthetic',type=Path,default=Path('data/roboflow/synthetic_v01'));p.add_argument('--out',type=Path,default=Path('data/processed/audit_v01'));p.add_argument('--blue-group',default=None,help='Use only after visually confirming actual blue court group');p.add_argument('--phash-threshold',type=int,default=6);a=p.parse_args()
    if not 0<=a.phash_threshold<=63:p.error('Threshold must be 0–63')
    run(a.real,a.synthetic,a.out,a.blue_group,a.phash_threshold)
