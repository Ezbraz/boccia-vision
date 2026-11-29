"""Repair the 48 rclone-escaped names flagged by Boccia Vision audit v01."""
import argparse
import csv
import json
from pathlib import Path, PureWindowsPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--apply', action='store_true', help='Rename files; otherwise only validate and preview.')
    args = parser.parse_args()
    root = args.root.resolve()
    audit = root / 'data/processed/audit_v01'
    images = root / 'data/roboflow/real_v01/images'
    with (audit / 'image_audit.csv').open(encoding='utf-8-sig', newline='') as f:
        missing = [row for row in csv.DictReader(f) if row['status'] == 'missing' and row['group'] == 'paris2024_cristina_bc2' and row['domain'] == 'real']
    report = json.loads((audit / 'audit_report.json').read_text(encoding='utf-8-sig'))
    if not missing:
        print('No missing Cristina images in this audit. Nothing to do.')
        return
    if len(missing) != 48:
        raise SystemExit(f'Expected 48 missing Cristina images, got {len(missing)}. No changes.')
    extras = [PureWindowsPath(p) for p in report['extras']]
    extras = [p.name for p in extras if p.parent == PureWindowsPath('data/roboflow/real_v01/images') and '.rf.' in p.name]
    lookup = {}
    for name in extras:
        key = name.rsplit('.rf.', 1)[1]
        if key in lookup:
            raise SystemExit(f'Ambiguous Roboflow suffix {key}. No changes.')
        lookup[key] = name
    changes = []
    fixed = 0
    for row in missing:
        name = row['file_name']
        if PureWindowsPath(name).name != name or '.rf.' not in name:
            raise SystemExit('Unexpected file name. No changes.')
        key = name.rsplit('.rf.', 1)[1]
        srcname = lookup.get(key)
        if srcname is None or srcname != name.replace('\uff5c', '\u201b\uff5c'):
            raise SystemExit(f'Unexpected mapping for {key}. No changes.')
        src, dst = images / srcname, images / name
        if dst.is_file() and not src.exists():
            fixed += 1
            continue
        if not src.is_file() or dst.exists():
            raise SystemExit(f'Missing source or existing destination for {key}. No changes.')
        changes.append((src, dst))
    if len({src for src, _ in changes}) != len(changes) or len({dst for _, dst in changes}) != len(changes):
        raise SystemExit('Non-unique mapping. No changes.')
    print(f'Validated: {len(changes)} renames; {fixed} already fixed.')
    if not args.apply:
        print('Dry run: no files modified. Run with --apply to rename.')
        return
    for src, dst in changes:
        if dst.exists():
            raise SystemExit(f'Destination appeared during execution: {dst}')
        src.rename(dst)
    print(f'Renamed {len(changes)} images. No annotations modified. Rerun the audit.')


if __name__ == '__main__':
    main()
