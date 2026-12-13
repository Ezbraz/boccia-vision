#!/usr/bin/env python3
"""Boccia Vision: isolated V02 download (default: read-only remote preflight).

Run from repo root. --apply downloads into data/roboflow/{real,synthetic}_v02.
Requires rclone remote boccia_drive and Pillow for actual image verification.
Never writes to V01, processed datasets or training runs. Does not create splits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

DRIVE_DATA_FOLDER_ID = "12im3QZE-9AKgwfJ4McS32XXAsibe1jyi"
CLASSES = ["blue_ball", "red_ball", "white_ball"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
# Frozen reference: artifacts prepared for V02 on 2026-12-01.
SNAPSHOTS = {
    "real_v02": {
        "count": 64, "annotations": 349,
        "groups": {"real_v02_match01_redfloor": 24, "real_v02_match02_beigebrownfloor": 40},
        "class_counts": {"blue_ball": 164, "red_ball": 127, "white_ball": 58},
        "coco": "real_v02_merged_annotations.coco.json",
        "hashes": {
            "real_v02_merged_annotations.coco.json": "dd1f063343422db0124a0bbaca07bcbcaf944f10438458b0571326088f0dfd1a",
            "real_v02_yolo26_labels.zip": "3256eba107b2aac4f500739071123eabca4c06125938f479ff59903539a855e2",
            "real_v02_yolo26_image_manifest.csv": "f2358569349191f2d3d53ded6e6fd352e35bc562e0d01f0d74b09a430cb8fc21",
            "real_v02_yolo26_validation_report.json": "22c9d22b6b00257fe85649217758c9045c07ea855b44c6d00f9b1c9ef334db9b",
        },
        "images": set(
            f"real_v02_match01_redfloor_{n}.png" for n in
            "0304 0343 0352 0359 0404 0443 0556 0746 0759 0825 0833 0903 0931 0932 0934 1008 1012 1013 1014 1015 1052 1116 1117 1118".split()
        ) | set(
            f"real_v02_match02_beigebrownfloor_{n}.png" for n in
            "1932 1935 2055 2102 2218 2252 2307 2532 2541 2718 2756 2907 3011 3042 3224 3434 3751 4009 4202 4225 4226 4400 4513 4613 4701 4819 4933 5107 5118 5338 5531 5827 5912 10027 10050 10338 10518 10714 10853 11140".split()
        ),
    },
    "synthetic_v02": {
        "count": 114, "annotations": 3350,
        "groups": {"synthetic_v02_gym06": 31, "synthetic_v02_gym07": 42, "synthetic_v02_gym08": 41},
        "class_counts": {"blue_ball": 1454, "red_ball": 1120, "white_ball": 776},
        "coco": "synthetic_v02_annotations.coco.json",
        "hashes": {
            "synthetic_v02_annotations.coco.json": "0f8ff688f5db2c00062fadf503b087542b30875e50d299e51aad4c4d7e6cb372",
            "synthetic_v02_yolo26_labels.zip": "a288ac639f05ee27cd95510f1f2b73f6e895229283243eb6b3d5346ef725a7a4",
            "synthetic_v02_yolo26_image_manifest.csv": "8b520e04d006963584c0095c780750647bbd4bc6213b582fd3740364e1671de5",
            "synthetic_v02_yolo26_validation_report.json": "47a0b4246b4ce178843bc7119387325c5bc468034cfcfe548182d10c8abb5cd6",
        },
        "images": {
            f"synthetic_v02_gym{g:02d}_batch{b:02d}{'_menor' if (g,b)==(8,1) else ''}_{n:04d}.png"
            for g, batches in ((6,3),(7,4),(8,4)) for b in range(1,batches+1) for n in range(1,11)
        } | {"synthetic_v02_gym06_free_0001.png", "synthetic_v02_gym07_free_0001.png",
             "synthetic_v02_gym07_free_0002.png", "synthetic_v02_gym08_batch04_free.png"},
    },
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rclone(*args):
    cmd = ["rclone", *map(str, args)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", errors="replace", check=False)
    require(result.returncode == 0, f"rclone failed ({result.returncode}):\n{result.stderr[-4000:]}\n{result.stdout[-1000:]}")
    return result.stdout


def needed(spec):
    return spec["images"] | set(spec["hashes"])


def guard_path(root, path):
    """Reject symlinks/junctions in output path, including existing ancestors."""
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        require(not current.is_symlink() and not getattr(current, "is_junction", lambda: False)(),
                f"Link/junction forbidden: {current}")
        require(current.resolve() == current, f"Redirected path: {current}")
        if current.exists():
            require(current.is_dir(), f"Expected directory: {current}")


def preflight_remote(name, remote, folder_id):
    spec = SNAPSHOTS[name]
    src = f"{remote}:roboflow/{name}"
    files = rclone("lsf", src, "--files-only", "--drive-root-folder-id", folder_id).splitlines()
    require(len(files) == len(set(files)), f"Duplicate remote filenames: {name}")
    missing = needed(spec) - set(files)
    extra_images = {f for f in files if Path(f).suffix.lower() in IMAGE_EXTENSIONS} - spec["images"]
    require(not missing and not extra_images,
            f"Unexpected remote inventory {name}: missing={sorted(missing)}, extra_images={sorted(extra_images)}")
    print(f"Remote {name}: {spec['count']} images + {len(spec['hashes'])} required artifacts; OK")
    return src


def validate_local(name, directory):
    from PIL import Image
    spec = SNAPSHOTS[name]
    entries = list(directory.iterdir())
    require(all(p.is_file() and not p.is_symlink() and p.resolve() == p for p in entries),
            f"Unexpected subdirectory or link: {directory}")
    actual = {p.name for p in entries}
    require(actual == needed(spec), f"Unexpected local inventory {directory}: missing={sorted(needed(spec)-actual)}, extra={sorted(actual-needed(spec))}")
    for filename, expected in spec["hashes"].items():
        require(sha(directory/filename) == expected, f"Artifact SHA-256 mismatch: {filename}")
    prefix = name + "_yolo26_"
    manifest_path = directory/(prefix+"image_manifest.csv")
    report_path = directory/(prefix+"validation_report.json")
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == spec["count"] and {r["file_name"] for r in rows} == spec["images"], f"Manifest inventory mismatch: {name}")
    require(Counter(r["source_group"] for r in rows) == spec["groups"], f"Source groups mismatch: {name}")
    report = read_json(report_path)
    require(report["source_coco_sha256"] == sha(directory/spec["coco"]) and report["classes"] == CLASSES,
            f"Invalid COCO reference/class mapping: {name}")
    coco = read_json(directory/spec["coco"])
    require(len(coco["images"]) == spec["count"] and {i["file_name"] for i in coco["images"]} == spec["images"] and len(coco["annotations"]) == spec["annotations"], f"COCO inventory mismatch: {name}")
    expected_labels = {"labels/"+Path(r["file_name"]).stem+".txt" for r in rows}
    counts = Counter()
    with zipfile.ZipFile(directory/(prefix+"labels.zip")) as z:
        names = z.namelist()
        require(len(names)==len(set(names)) and set(names)==expected_labels|{"README.txt","image_manifest.csv","validation_report.json"}, f"Unexpected ZIP entries: {name}")
        require(z.testzip() is None, f"Damaged ZIP: {name}")
        require(z.read("image_manifest.csv")==manifest_path.read_bytes() and z.read("validation_report.json")==report_path.read_bytes(), f"ZIP metadata mismatch: {name}")
        for r in rows:
            filename=r["file_name"]
            image_path=directory/filename
            expected_size=(int(r["image_width"]),int(r["image_height"]))
            with Image.open(image_path) as img:
                require(img.format=="PNG" and img.size==expected_size, f"Image dimensions or format mismatch: {filename}")
                img.verify()
            with Image.open(image_path) as img:
                img.load()
            entry="labels/"+Path(filename).stem+".txt"
            require(r["label_file"]==entry,f"Wrong label reference: {filename}")
            lines=z.read(entry).decode("utf-8-sig").splitlines()
            lines=[line.split() for line in lines if line.strip()]
            require(len(lines)==int(r["annotations"]) and len({tuple(t) for t in lines})==len(lines), f"Label count or duplicates: {filename}")
            for t in lines:
                require(len(t)==5 and t[0] in {"0","1","2"},f"Invalid class/label: {filename}")
                x,y,w,h=map(float,t[1:]); e=1e-6
                require(all(math.isfinite(v) for v in (x,y,w,h)) and w>0 and h>0 and x-w/2>=-e and y-h/2>=-e and x+w/2<=1+e and y+h/2<=1+e, f"Invalid bbox: {filename}")
                counts[CLASSES[int(t[0])]]+=1
    require(counts==spec["class_counts"] and sum(counts.values())==spec["annotations"],f"Annotation totals mismatch: {name}")
    print(f"Validated {name}: {len(rows)} decoded images, {len(expected_labels)} labels, {sum(counts.values())} boxes; all 4 artifact hashes match.")


def transfer(name, src, dest, folder_id, listing, copy):
    flags=["--files-from-raw",str(listing),"--drive-root-folder-id",folder_id]
    if copy:
        print(f"Downloading {name} to temporary directory...",flush=True)
        rclone("copy",src,dest,*flags,"--immutable")
    validate_local(name,dest)
    # Google Drive normally exposes MD5 for PNG/JSON/ZIP/CSV. --download
    # explicitly compares content even if a remote checksum is unavailable.
    print(f"Checking downloaded bytes against Drive: {name}...",flush=True)
    rclone("check",src,dest,*flags,"--download","--one-way")
    print(f"Remote/local content check OK: {name}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true",help="List and validate remote filenames only (default)")
    mode.add_argument("--apply",action="store_true",help="Download and validate; never overwrite an existing dataset")
    p.add_argument("--source",choices=("all","real","synthetic"),default="all")
    p.add_argument("--remote",default="boccia_drive")
    p.add_argument("--drive-folder-id",default=DRIVE_DATA_FOLDER_ID)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    root=a.root.resolve(); raw=root/"data"/"roboflow"
    require((root/"README.md").is_file() and (root/"scripts").is_dir(),f"Not a repository root: {root}")
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*",a.remote) and re.fullmatch(r"[A-Za-z0-9_-]+",a.drive_folder_id),"Invalid remote name or Drive folder ID")
    require(shutil.which("rclone"),"rclone not found in PATH")
    require(a.remote+":" in rclone("listremotes").splitlines(),f"Remote not configured: {a.remote}")
    selected=list(SNAPSHOTS) if a.source=="all" else [a.source+"_v02"]
    guard_path(root,raw)
    sources={}
    for name in selected:
        dest=raw/name
        guard_path(root,dest)
        sources[name]=preflight_remote(name,a.remote,a.drive_folder_id)
        print(f"  Destination: {dest} ({'already exists: verify only' if dest.exists() else 'new directory'})")
    print(f"Total: {sum(SNAPSHOTS[n]['count'] for n in selected)} images, {sum(SNAPSHOTS[n]['annotations'] for n in selected)} annotations")
    if not a.apply:
        print("DRY RUN OK: remote names verified; no local or remote files written. Content/labels/dimensions are checked with --apply.")
        return 0
    try:
        import PIL
    except ImportError as exc:
        raise RuntimeError("Pillow is required. Use the project's YOLO .venv.") from exc
    raw.mkdir(parents=True,exist_ok=True)
    # Stage all new datasets, check them all, then publish. Existing folders
    # are only validated, never modified. A failed transfer leaves no partial
    # dataset in the final location.
    with tempfile.TemporaryDirectory(prefix=".download_v02_",dir=raw) as tmp:
        stage=Path(tmp).resolve(); pending=[]
        for name in selected:
            dest=raw/name
            listing=stage/(name+"_files.txt")
            listing.write_text("\n".join(sorted(needed(SNAPSHOTS[name])))+"\n",encoding="utf-8")
            if dest.exists():
                transfer(name,sources[name],dest,a.drive_folder_id,listing,copy=False)
                print(f"Existing dataset preserved: {dest}")
            else:
                target=stage/name; target.mkdir()
                transfer(name,sources[name],target,a.drive_folder_id,listing,copy=True)
                pending.append((target,dest))
        for target,dest in pending:
            guard_path(root,dest)
            require(not dest.exists(),f"Destination appeared during transfer: {dest}")
        for target,dest in pending:
            # Windows rename fails if destination exists. No replace() used.
            target.rename(dest)
            print(f"Created: {dest}")
    print("PASS: selected V02 datasets verified. V01, processed data and runs were not modified.")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError,OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
