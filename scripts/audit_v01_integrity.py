"""Read-only audit of Boccia Vision experiment V01. Run from repository root."""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, json, re, zipfile

EXPECTED_MANIFEST_SHA = "bae97a7124b928d527b4d2be450ae88195dcd56d830d431e2aaee41021cd1609"
COUNTS = {"train":240, "val":125, "test_real":123, "test_p1p2":113,
          "test_synthetic":49, "test_blue":60}
SOURCES = ("real","synthetic","hybrid")
SEEDS = (13,18,42,123,2026)
EXT = {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    root=p.parse_args().root.resolve()
    base=root/"data/processed/experiment_v01_seed42"
    reference=root/"experiments/v01/boccia_v01_split_seed42.csv"
    issues=[]
    def check(ok,msg):
        if not ok: issues.append(msg)
        return ok
    if not reference.is_file():
        print("FAIL: missing reference",reference); return 1
    rows=read_csv(reference)
    ref_hash=sha(reference)
    check(ref_hash==EXPECTED_MANIFEST_SHA,"Reference manifest differs from uploaded snapshot")
    check(len(rows)==1206,"Reference row count != 1206")
    check(len({r["output_name"] for r in rows})==1206,"Duplicate output names")
    manifest=base/"split_manifest.csv"
    if not manifest.is_file():
        print("FAIL: missing processed manifest",manifest); return 1
    digest=sha(manifest)
    check(read_csv(manifest)==rows,"Processed manifest rows differ from reference")
    print("Reference SHA-256:",ref_hash)
    print("Processed SHA-256:",digest)
    # Historical image hashes already stored in the reference. Check raw data too.
    raw_ok=0
    for r in rows:
        path=root/Path(r["path"].replace("\\","/"))
        if check(path.is_file(),f"Missing original image: {path}"):
            raw_ok+=check(sha(path)==r["file_sha256"],f"Original image changed: {path}")
    print(f"Original images matching historical hashes: {raw_ok}/{len(rows)}")
    # Compare the current source label archives, without extracting or writing.
    labels={}
    for domain in ("real","synthetic"):
        zp=root/f"data/roboflow/{domain}_v01/{domain}_v01_yolo26_labels.zip"
        if not check(zp.is_file(),f"Missing source label archive: {zp}"): continue
        with zipfile.ZipFile(zp) as z:
            for r in rows:
                if r["domain"]!=domain: continue
                entry="labels/"+Path(r["file_name"]).stem+".txt"
                try: lines=[l.split() for l in z.read(entry).decode("utf-8-sig").splitlines() if l.strip()]
                except KeyError:
                    issues.append(f"Missing archived label: {zp.name}/{entry}");continue
                check(len(lines)==int(r["annotations"]),f"Archived label count mismatch: {entry}")
                if check(all(len(t)==5 and t[0] in {"0","1","2"} for t in lines),f"Invalid archived label: {entry}"):
                    labels[r["output_name"]]=lines
    image_ok=label_ok=image_total=label_total=0
    for mode in ("generic","color"):
        for source in SOURCES:
            dest=base/mode/source
            for split,count in COUNTS.items():
                rr=[r for r in rows if (r["role"]=="pool" and split=="train" and r["train_"+source]=="1") or (split!="train" and r["role"]==split)]
                expected={r["output_name"]:r for r in rr}
                check(len(expected)==count,f"Manifest count mismatch: {mode}/{source}/{split}")
                idir=dest/"images"/split
                ldir=dest/"labels"/split
                actual={f.name for f in idir.rglob("*") if f.is_file() and f.suffix.lower() in EXT}
                check(actual==set(expected),f"Image names mismatch {mode}/{source}/{split}: missing={sorted(set(expected)-actual)[:5]}, extra={sorted(actual-set(expected))[:5]}")
                check(sum(1 for f in idir.rglob("*") if f.is_file() and f.suffix.lower() in EXT)==len(actual),f"Duplicate image basenames: {idir}")
                expected_labels={Path(n).stem+".txt" for n in expected}
                actual_labels={f.name for f in ldir.rglob("*.txt") if f.is_file()}
                check(actual_labels==expected_labels,f"Label names mismatch: {ldir}")
                check(sum(1 for f in ldir.rglob("*.txt") if f.is_file())==len(actual_labels),f"Duplicate label basenames: {ldir}")
                for name,r in expected.items():
                    image_total+=1;label_total+=1
                    ip=idir/name;lp=ldir/(Path(name).stem+".txt")
                    if check(ip.is_file(),f"Missing processed image: {ip}"):
                        image_ok+=check(sha(ip)==r["file_sha256"],f"Processed image changed: {ip}")
                    if check(lp.is_file(),f"Missing processed label: {lp}"):
                        got=[l.split() for l in lp.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
                        if name in labels:
                            want=labels[name] if mode=="color" else [["0"]+t[1:] for t in labels[name]]
                            label_ok+=check(got==want,f"Processed label differs from source archive: {lp}")
            print(f"Checked {mode}/{source}")
    jobs_ok=0
    out=root/"runs/experiment_v01"
    for source in SOURCES:
        for seed in SEEDS:
            for aug in ("off","on"):
                job=out/f"generic_{source}_aug_{aug}_seed{seed}"
                path=job/"job.json"
                if not check(path.is_file(),f"Missing historical job: {path}"):continue
                meta=json.loads(path.read_text(encoding="utf-8"))
                good=check(meta.get("manifest_sha256")==digest,f"Historical job manifest hash mismatch: {job.name}")
                good=check((job/"completed.json").is_file(),f"Missing completion marker: {job.name}") and good
                jobs_ok+=good
    print(f"Processed images matching historical hashes: {image_ok}/{image_total}")
    print(f"Processed labels matching current V01 archives: {label_ok}/{label_total}")
    print(f"Historical generic jobs matching processed manifest: {jobs_ok}/30")
    print("NOTE: label archive comparison does not independently prove historical label bytes.")
    if issues:
        print(f"FAIL: {len(issues)} discrepancies")
        for issue in issues[:30]:print(" -",issue)
        if len(issues)>30:print("Additional discrepancies:",len(issues)-30)
        return 1
    print("PASS: all checks succeeded; no files modified.")
    return 0
if __name__=="__main__":raise SystemExit(main())
