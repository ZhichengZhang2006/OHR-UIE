"""Paired luminance/chroma intervention on the frozen OHR enhancement residual."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ohr.data import PairedDataset, read_rgb, to_tensor
from ohr.metrics import paired_metrics
from ohr.runtime import environment, load_checkpoint, sha256, write_json

MODES = ('raw', 'full', 'half', 'luminance', 'chroma')
PARENT = 'fc0d22ee68310095320259d9a51bdcbc1de3a8a7985cbefbb4817e3187d34981'
DETECTOR = '76f3f6bbbeef9b0fbb2ae96d559833214d5829717dd65f3fb4a9210963257af5'


def interventions(raw, enhanced):
    # Work in encoded RGB, decomposing the displayed parent correction before
    # the final branch-specific clamp. The two components sum to the correction.
    full = enhanced.clamp(0, 1)
    change = full - raw
    luma = (change * change.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0)
    yield 'raw', raw
    yield 'full', full
    yield 'half', (raw + full) * .5
    yield 'luminance', (raw + luma).clamp(0, 1)
    yield 'chroma', (full - luma).clamp(0, 1)


def rgb(tensor):
    return tensor.permute(1, 2, 0).contiguous().cpu().numpy()


def uieb(model, manifest, out):
    data = PairedDataset(str(manifest))
    assert len(data) == 89
    rows = []
    for sample in data:
        x = sample['input'].cuda()
        target = rgb(sample['target'])
        for mode, y in interventions(x, model(x[None])[0]):
            rows.append({'id': sample['id'], 'mode': mode, **paired_metrics(rgb(y), target)})
    with (out / 'uieb_per_image.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return {m: {k: float(np.mean([r[k] for r in rows if r['mode'] == m]))
                for k in rows[0] if k not in ('mode', 'id')} for m in MODES}


def duo(model, args, out):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    import duo_model  # Register the frozen detector's custom layers.

    annotations = args.data / 'DUO/annotations/instances_train.json'
    coco = COCO(str(annotations))
    coco.dataset.setdefault('info', {})
    paths = sorted((args.detector / 'data/duo/images/val').glob('train_*.jpg'))
    ids = [int(path.stem.split('_')[1]) for path in paths]
    if len(set(ids)) != 631 or len(ids) != 631 or not set(ids) <= coco.imgs.keys():
        raise ValueError('DUO validation membership mismatch')
    (out / 'duo_val_ids.json').write_text(json.dumps(ids))
    weights = args.detector / 'runs/full/weights/best.pt'
    if sha256(weights) != DETECTOR:
        raise ValueError('Detector fingerprint mismatch')
    detector = YOLO(str(weights))
    labels = {c['name'].lower(): c['id'] for c in coco.cats.values()}
    classes = {i: labels[n.lower()] for i, n in detector.names.items()}
    if set(classes.values()) != set(labels.values()):
        raise ValueError('Category mismatch')
    settings = dict(imgsz=640, rect=False, conf=.001, iou=.7, half=False,
                    max_det=300, device=0, augment=False, verbose=False)
    # Keep compact per-image arrays on disk, scoring only one condition at a time.
    handles = {m: (out / f'duo_{m}.jsonl').open('w') for m in MODES}
    try:
        for i, (ident, path) in enumerate(zip(ids, paths), 1):
            im = read_rgb(path)
            if im.size != (coco.imgs[ident]['width'], coco.imgs[ident]['height']):
                raise ValueError(f'DUO geometry mismatch: {ident}')
            raw = to_tensor(im).cuda()
            for mode, y in interventions(raw, model(raw[None])[0]):
                arr = np.rint(rgb(y) * 255).astype(np.uint8)[:, :, ::-1].copy()
                boxes = detector.predict(arr, **settings)[0].boxes.data.cpu().tolist()
                dets = [dict(image_id=ident, category_id=classes[int(c)],
                             bbox=[x, yy, x2-x, y2-yy], score=s)
                        for x, yy, x2, y2, s, c in boxes]
                handles[mode].write(json.dumps(dets, separators=(',', ':')) + '\n')
            if i % 50 == 0:
                print('DUO images:', i, '/', len(ids), flush=True)
    finally:
        for file in handles.values():
            file.close()
    metrics = {}
    for mode in MODES:
        with (out / f'duo_{mode}.jsonl').open() as file:
            preds = [box for line in file for box in json.loads(line)]
        evaluator = COCOeval(coco, coco.loadRes(preds), 'bbox')
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        metrics[mode] = dict(zip(('ap','ap50','small_ap','ar100'),
                                 map(float, evaluator.stats[[0,1,3,8]])))
    return metrics, {'id_sha256': sha256(out / 'duo_val_ids.json'),
                     'annotation_sha256': sha256(annotations), 'settings': settings}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    weight = args.prior / 'parents/UIEB.pt'
    if sha256(weight) != PARENT:
        raise ValueError('Parent fingerprint mismatch')
    model = load_checkpoint(weight, torch.device('cuda:0'))[0].eval()
    manifest = args.prior / 'manifests/UIEB/val.csv'
    checks = torch.rand(3, 16, 23, device='cuda')
    assert all(torch.equal(t, checks) for _, t in interventions(checks, checks))
    image_scores = uieb(model, manifest, out)
    write_json(out / 'uieb.json', image_scores)
    if abs(image_scores['full']['psnr_db'] - 23.5779) > .01:
        raise ValueError('UIEB parent did not reproduce')
    scores, provenance = duo(model, args, out)
    gain = image_scores['full']['psnr_db'] - image_scores['raw']['psnr_db']
    assert gain > 0
    passes = [m for m in ('half', 'luminance', 'chroma')
              if image_scores[m]['psnr_db'] - image_scores['raw']['psnr_db'] >= .5 * gain
              and scores[m]['ap'] >= scores['raw']['ap'] - .01
              and scores[m]['small_ap'] >= scores['raw']['small_ap'] - .02]
    write_json(out / 'results.json', {'uieb': image_scores, 'duo_val': scores,
               'eligible': passes, 'protocol': provenance, 'parent_sha256': PARENT,
               'detector_sha256': DETECTOR, 'uieb_manifest_sha256': sha256(manifest),
               'code_sha256': sha256(__file__), 'environment': environment()})
    print('Finished. Eligible configurations:', passes, flush=True)


if __name__ == '__main__':
    main()
