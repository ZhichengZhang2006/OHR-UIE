"""A single OHR-Small checkpoint for five paired underwater enhancement datasets."""
import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ohr.data import read_rgb
from ohr.metrics import paired_metrics
from ohr.model import build_model
from ohr.runtime import atomic_save, environment, load_checkpoint, seed_everything, sha256, write_json
from tools.minimal_loss import compute_loss

DOMAINS = ('UIEB', 'LSUI', 'EUVP-s', 'EUVP-d', 'UFO')
EPOCHS = 64
PER_DOMAIN = 256
PARENT = 'fc0d22ee68310095320259d9a51bdcbc1de3a8a7985cbefbb4817e3187d34981'


def prepare(home, frozen, data):
    rows, hashes = [], {}
    for domain in DOMAINS:
        for split in ('test', 'val', 'train'):
            path = frozen / domain / f'{split}.csv'
            hashes[f'{domain}/{split}'] = sha256(path)
            with path.open(encoding='utf-8-sig', newline='') as file:
                for row in csv.DictReader(file):
                    record = dict(domain=domain, split=split, id=row['id'])
                    for key in ('input', 'target'):
                        src = row.get('source_' + key) or row[key]
                        suffix = src.replace('\\', '/').split('/UnderWaterDataset/', 1)[1]
                        record[key] = str(data / suffix)
                    rows.append(record)

    def decode(row):
        arrays = [np.asarray(read_rgb(row[key]).resize((256, 256), Image.Resampling.BILINEAR))
                  for key in ('input', 'target')]
        return arrays, [hashlib.sha256(v.tobytes()).hexdigest() for v in arrays]

    cache = np.lib.format.open_memmap(home/'images.npy', mode='w+', dtype='uint8',
                                      shape=(len(rows), 2, 256, 256, 3))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(rows), 64):
            for j, (arrays, signatures) in enumerate(pool.map(decode, rows[start:start+64]), start):
                cache[j] = arrays
                rows[j]['hashes'] = signatures
    cache.flush()
    held = {s: {h for r in rows if r['split'] == s for h in r['hashes']} for s in ('test', 'val')}
    source = {h for r in rows if r['domain'] == 'UIEB' and r['split'] in ('train','val') for h in r['hashes']}
    for row in rows:
        seen = set(row['hashes'])
        blocked = held['test'] if row['split'] == 'val' else held['test'] | held['val']
        row['keep'] = row['split'] == 'test' or not (seen & blocked)
        row['parent_overlap'] = bool(seen & source)
    write_json(home/'audit.json', {'manifest_hashes': hashes, 'rows': rows})
    return rows


def batches(cache, indices, flip=False, rng=None):
    for begin in range(0, len(indices), 8):
        batch = np.asarray(cache[indices[begin:begin+8]])
        if flip:
            mask = rng.random(len(batch)) < .5
            batch[mask] = batch[mask, :, :, ::-1, :]
        t = torch.from_numpy(batch).to('cuda').float().permute(0,1,4,2,3) / 255
        yield t[:,0], t[:,1]


@torch.inference_mode()
def validation(model, cache, split):
    model.eval()
    values = {}
    for domain, indices in split.items():
        scores = []
        for x, target in batches(cache, indices):
            mse = (model(x).clamp(0,1)-target).square().flatten(1).mean(1)
            scores.extend((-10*mse.log10()).tolist())
        values[domain] = float(np.mean(scores))
    return values


def train_epoch(model, opt, cache, order, rng, epoch, lr):
    opt.param_groups[0]['lr'] = lr
    model.set_reliability_strength(min(1., max(0., (epoch-3)/8)))
    model.train()
    total = 0.
    for batch_idx, (x, target) in enumerate(batches(cache, order, True, rng)):
        opt.zero_grad(set_to_none=True)
        for xx, tt in zip(x.split(4), target.split(4)):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y, aux = model(xx, return_aux=True)
            loss, _ = compute_loss(y.float(), tt, xx, aux, {'name':'minimal','mode':'adaptive','grad_floor':1e-12})
            if epoch == 1 and batch_idx == 0 and (y.shape != tt.shape or not loss.isfinite()):
                raise ValueError('First batch has an invalid output shape or nonfinite loss.')
            (loss * .5).backward()
            total += loss.detach().item()*len(xx)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
    return total / len(order)


def train(home, cache, splits):
    seed_everything(42)
    model = build_model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    history, best = [], -math.inf
    for epoch in range(1, EPOCHS+1):
        rng = np.random.default_rng(42+epoch)
        order = np.concatenate([rng.choice(splits['train'][d], PER_DOMAIN, replace=False)
                                for d in splits['train']])
        rng.shuffle(order)
        lr = (.001*epoch/3 if epoch <= 3 else .00004 + .00096*(1+math.cos(math.pi*(epoch-4)/60))/2)
        loss = train_epoch(model, opt, cache, order, rng, epoch, lr)
        record = dict(epoch=epoch, lr=lr, loss=loss)
        if epoch >= 12 and epoch % 4 == 0:
            scores = validation(model, cache, splits['val'])
            macro = float(np.mean(list(scores.values())))
            record.update(val=scores, macro_psnr=macro)
            if macro > best:
                best = macro
                atomic_save({'model':model.state_dict(), 'model_config':model.config.__dict__,
                             'epoch':epoch, 'macro_psnr':best}, home/'best.pt')
        history.append(record)
        write_json(home/'history.json', {'epochs':history})
        print(record, flush=True)


@torch.inference_mode()
def evaluate(home, cache, rows, splits, parent):
    models = {'raw':None, 'UIEB_only':load_checkpoint(parent,'cuda')[0].eval(),
              'shared':load_checkpoint(home/'best.pt','cuda')[0].eval()}
    results, summary = [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for d, ids in splits['test'].items():
            summary[d] = {}
            for name, model in models.items():
                group = []
                for offset, (x,t) in enumerate(batches(cache, ids)):
                    y = x if model is None else model(x).clamp(0,1)
                    a,b = (v.permute(0,2,3,1).cpu().numpy() for v in (y,t))
                    vals = list(pool.map(paired_metrics,a,b))
                    for j,m in enumerate(vals):
                        r = rows[ids[offset*8+j]]
                        group.append(dict(dataset=d, method=name,id=r['id'],parent_overlap=r['parent_overlap'],**m))
                results.extend(group)
                clean = [r for r in group if not r['parent_overlap']]
                def means(records):
                    return {k:float(np.mean([r[k] for r in records])) for k in ('psnr_db','ssim_gaussian11','deltae00')}
                summary[d][name] = dict(n=len(group),mean=means(group),clean_n=len(clean),
                                        clean_mean=means(clean) if clean else None)
            print('Test',d,summary[d],flush=True)
    with (home/'per_image.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,results[0].keys())
        w.writeheader()
        w.writerows(results)
    write_json(home/'results.json', {'datasets':summary, 'checkpoint_sha256':sha256(home/'best.pt'),
               'epoch':load_checkpoint(home/'best.pt','cpu')[1]['epoch'], 'parent_sha256':sha256(parent),
               'source_sha256':sha256(__file__), 'environment':environment(),
               'counts':{s:{d:len(ids) for d,ids in domains.items()} for s,domains in splits.items()}})


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    parent=args.prior/'parents/UIEB.pt'
    assert sha256(parent)==PARENT
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    rows=prepare(args.output,args.prior/'frozen',args.data)
    cache=np.load(args.output/'images.npy',mmap_mode='r')
    splits={s:{d:np.array([i for i,r in enumerate(rows) if r['keep'] and r['domain']==d and r['split']==s])
               for d in DOMAINS} for s in ('train','val','test')}
    train(args.output,cache,splits)
    evaluate(args.output,cache,rows,splits,parent)
