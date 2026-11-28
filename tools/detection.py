"""Optional Ultralytics adapter. Provide YOUR underwater detector and labels.

Protocol F: same fixed checkpoint, raw test vs enhanced test.
Protocol R: retrain raw/enhanced detectors with identical initialization/settings.
Not enhancer-detector joint training. Optional dependency is not CPU-smoke tested.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from ohr.runtime import write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['train','val'],required=True)
    p.add_argument('--model',required=True,help='Existing local .pt checkpoint; no implicit model download.')
    p.add_argument('--data',required=True);p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--imgsz',type=int,default=640);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='0');p.add_argument('--workers',type=int,default=0)
    p.add_argument('--project',default='runs/detection');p.add_argument('--name',required=True)
    a=p.parse_args()
    if not Path(a.model).is_file():raise FileNotFoundError('Supply a local detector checkpoint.')
    import ultralytics
    from ultralytics import YOLO
    model=YOLO(a.model)
    common=dict(data=a.data,imgsz=a.imgsz,batch=a.batch,device=a.device,workers=a.workers,
                project=a.project,name=a.name,exist_ok=False)
    if a.mode=='val':
        results=model.val(**common,split=a.split,conf=.001,iou=.7,half=False,save_json=True,plots=False)
    else:
        results=model.train(**common,epochs=a.epochs,seed=a.seed,deterministic=True,amp=True,
                            pretrained=True,patience=0,val=True,split='val')
    values={k:float(v) for k,v in getattr(results,'results_dict',{}).items()}
    # Use Ultralytics' resolved output directory (it may choose a numbered suffix).
    save_dir=Path(getattr(results,'save_dir',Path(a.project)/a.name))
    write_json(save_dir/'adapter_protocol.json',{'arguments':vars(a),'metrics':values,
              'ultralytics_version':ultralytics.__version__,'input_weights_sha256':sha256(a.model),
              'data_yaml_sha256':sha256(a.data),'scope':'separate detector train/validation, not joint enhancer training'})
    print(values)


if __name__=='__main__':main()

