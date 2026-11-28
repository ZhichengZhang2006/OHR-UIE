"""Detect cross-split path, group, id and exact input-file duplicate leakage."""
from __future__ import annotations
import argparse
from pathlib import Path
from ohr.data import read_manifest,read_rgb
from ohr.runtime import sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifests',nargs='+');p.add_argument('--output',default='reports/data_audit.json')
    a=p.parse_args();known={k:{} for k in ('id','input','hash','target','target_hash','group')};issues=[];counts={};empty_groups=0
    for path in a.manifests:
        label=str(Path(path).resolve());rows=read_manifest(path,True);counts[label]=len(rows)
        for r in rows:
            im,t=read_rgb(r['input']),read_rgb(r['target'])
            if im.size!=t.size:issues.append(f'Paired size mismatch {r["id"]}: {im.size}/{t.size}')
            keys={'id':r['id'],'input':r['input'],'hash':sha256(r['input']),'target':r['target'],'target_hash':sha256(r['target']),'group':r.get('group','')}
            if not keys['group']:empty_groups+=1
            for kind,key in keys.items():
                if not key:continue
                prev=known[kind].get(key)
                if prev and prev!=label:issues.append(f'{kind} leakage: {key} between {prev} and {label}')
                known[kind][key]=label
    report={'counts':counts,'issues':sorted(set(issues)),'missing_group_rows':empty_groups,
            'limitations':'Hashes detect exact files, not near-duplicate frames; manually audit scenes/videos and target provenance.'}
    write_json(a.output,report);print(report)
    if issues:raise SystemExit(2)


if __name__=='__main__':main()

