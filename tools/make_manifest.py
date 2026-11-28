"""Pair by relative path WITHOUT extension; never by directory sort position."""
from __future__ import annotations
import argparse,csv,os
from pathlib import Path
from ohr.data import IMAGE_SUFFIXES


def scan(root):
    result={}
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES:
            key=f.relative_to(root).with_suffix('').as_posix()
            if key in result:raise ValueError(f'Duplicate image key: {key}')
            result[key]=f.resolve()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',required=True);p.add_argument('--target-dir')
    p.add_argument('--output',required=True)
    p.add_argument('--ids',help='Optional official split list: exact relative keys, one per line, without extension.')
    p.add_argument('--groups',help='Optional CSV with id,group. Scene/video/sequence group, not an arbitrary label.')
    a=p.parse_args();raw=scan(Path(a.input_dir));target=scan(Path(a.target_dir)) if a.target_dir else {}
    if not raw:raise ValueError('No input images found.')
    ids=sorted(raw)
    if a.ids:ids=[s.strip() for s in Path(a.ids).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate ids in split list.')
    if a.target_dir and not a.ids and set(raw)!=set(target):
        raise ValueError(f'Input/target key mismatch: input-only={sorted(set(raw)-set(target))[:5]}, target-only={sorted(set(target)-set(raw))[:5]}')
    groups={}
    if a.groups:
        with open(a.groups,encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['id'] in groups:raise ValueError('Duplicate group id.')
                groups[row['id']]=row['group']
    out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    def relative(f):
        try:return Path(os.path.relpath(f,out.parent)).as_posix()
        except ValueError:return str(f)  # Windows different drive
    records=[]
    for key in ids:
        if key not in raw or (a.target_dir and key not in target):raise ValueError(f'Unmatched key: {key}')
        records.append({'id':key,'input':relative(raw[key]),
                        'target':relative(target[key]) if a.target_dir else '',
                        'group':groups.get(key,'')})
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','input','target','group']);w.writeheader();w.writerows(records)
    print(f'{len(records)} entries -> {out}. No split was inferred.')


if __name__=='__main__':main()

