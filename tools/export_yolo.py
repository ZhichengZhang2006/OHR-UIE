"""Export enhanced YOLO images while preserving pixel geometry and label paths.

Input layout: root/images/{train,val,test}/... and root/labels/{train,val,test}/...
No EXIF transpose and no resize: label coordinates remain in stored pixel space.
"""
from __future__ import annotations
import argparse,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch,yaml
from ohr.data import IMAGE_SUFFIXES,read_rgb,to_tensor
from ohr.runtime import load_checkpoint,select_device,select_amp,autocast,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--root',required=True)
    p.add_argument('--data-yaml',required=True,help='Used for class names only; input root is explicit.')
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--amp',default='off',choices=['auto','off','bf16','fp16'])
    p.add_argument('--splits',nargs='+',default=['train','val','test'])
    a=p.parse_args();root=Path(a.root).resolve();out=Path(a.output).resolve()
    if out==root or root in out.parents:raise ValueError('Output must be outside source dataset.')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output directory must be empty.')
    device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(2)
    model,ck=load_checkpoint(a.checkpoint,device)
    with open(a.data_yaml,encoding='utf-8') as f:source=yaml.safe_load(f)
    if 'names' not in source:raise ValueError('Class names missing from data YAML.')
    config={'path':out.as_posix(),'names':source['names']};counts={};missing_labels=0
    with torch.inference_mode():
        for split in a.splits:
            if split not in ('train','val','test'):raise ValueError('Unexpected split name.')
            image_dir=root/'images'/split
            if not image_dir.exists():continue
            files=sorted(f for f in image_dir.rglob('*') if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
            if not files:continue
            destinations=set()
            for file in files:
                rel=file.relative_to(image_dir);dest=out/'images'/split/rel.with_suffix('.png')
                if dest in destinations:raise ValueError(f'Colliding output stem: {dest}')
                destinations.add(dest)
                raw=read_rgb(file,exif=False);x=to_tensor(raw)[None].to(device)
                with autocast(device,amp):y=model(x)
                pixels=np.rint(y[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                if pixels.shape[:2]!=(raw.height,raw.width):raise RuntimeError('Geometry changed.')
                dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pixels).save(dest)
                label=root/'labels'/split/rel.with_suffix('.txt')
                if label.exists():
                    target=out/'labels'/split/rel.with_suffix('.txt');target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(label,target)
                else:missing_labels+=1
            config[split]=f'images/{split}';counts[split]=len(files)
    if not counts:raise ValueError('No splits/images exported.')
    out.mkdir(parents=True,exist_ok=True)
    (out/'data.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    write_json(out/'export_protocol.json',{'counts':counts,'missing_label_files':missing_labels,
            'checkpoint_sha256':sha256(a.checkpoint),'amp':amp,'exif_transpose':False,'resize':False,
            'warning':'Missing labels are interpreted by downstream YOLO as negatives; verify that this is intentional.'})
    print(config)


if __name__=='__main__':main()

