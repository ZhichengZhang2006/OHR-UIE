"""Generate, but do not secretly launch, a predeclared controlled experiment grid."""
from __future__ import annotations
import argparse,copy
from pathlib import Path
import yaml
from ohr.runtime import load_config,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/small.yaml');p.add_argument('--output',default='configs/ablations')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=p.parse_args();base=load_config(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    variants={
      'full':{},
      'no_gate':{'model':{'use_reliability':False}},
      'no_affine':{'model':{'use_affine':False}},
      'diag_only':{'model':{'use_cross_channel':False}},
      'no_gain_condition':{'model':{'use_gain_condition':False}},
      'fixed_noise':{'model':{'use_noise_adaptation':False}},
      'no_edge':{'loss':{'edge':0.0}},
      'no_wavelet_loss':{'loss':{'wavelet':0.0}},
      'small_legacy_loss':{'loss':{'name':'legacy'}},
      'no_gate_legacy_loss':{'model':{'use_reliability':False},'loss':{'name':'legacy'}},
      'legacy_retrained':{'model':{'name':'legacy'},'loss':{'name':'legacy'}},
      'legacy_proposed_loss':{'model':{'name':'legacy'},'loss':{'name':'proposed'}},
    }
    runs=[]
    for name,overrides in variants.items():
        for seed in a.seeds:
            cfg=copy.deepcopy(base)
            for section,change in overrides.items():cfg[section].update(change)
            cfg['train']['seed']=seed;cfg['run_dir']=f'runs/{name}_seed{seed}'
            path=out/f'{name}_seed{seed}.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            runs.append({'name':name,'seed':seed,'command':f'python train.py --config {path.as_posix()} --device cuda'})
    write_json(out/'plan.json',{'runs':runs,'note':'Full grid is expensive. Pilot selected comparisons first; do not tune on test.'})
    print(f'Generated {len(runs)} configurations. No training was launched.')


if __name__=='__main__':main()

