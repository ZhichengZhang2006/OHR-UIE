"""Evaluate a frozen, project-owned DUO detector before and after OHR enhancement."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ohr.data import read_rgb, to_tensor
from ohr.runtime import load_checkpoint, sha256, write_json
from tools.evaluate_recovery import enhance, png


def evaluate_detector(home, detector_root, data_root, device):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    import duo_model  # Registration of the detector checkpoint's architecture.

    weights = detector_root / 'runs/full/weights/best.pt'
    with (detector_root / 'runs/full/results.csv').open(encoding='utf-8') as stream:
        epochs = len(list(csv.DictReader(stream)))
    if epochs != 100:
        raise ValueError(f'Frozen detector must have finished 100 rounds, observed {epochs}')
    ann = data_root / 'DUO/annotations/instances_test.json'
    coco = COCO(str(ann))
    # pycocotools 2.0.10 expects metadata that the DUO ground truth omits.
    coco.dataset.setdefault('info', {})
    images = sorted(coco.imgs.values(), key=lambda item: item['id'])
    if len(images) != 1111:
        raise ValueError(f'DUO held-out manifest changed: {len(images)}')
    yolo = YOLO(str(weights))
    labels = {c['name'].casefold(): c['id'] for c in coco.cats.values()}
    classes = {k: labels[name.casefold()] for k, name in yolo.names.items()}
    if len(set(classes.values())) != len(labels):
        raise ValueError('Detector and DUO annotation classes do not match')
    screen = json.loads((home / 'results/screen/decision.json').read_text(encoding='utf-8'))
    results = screen['results']['UIEB']
    candidate = screen['decision']['winner']
    if candidate is None:
        # Report the only candidate on the low route; keep the detection status exploratory.
        candidates = [name for name in results if name != 'S0']
    else:
        candidates = [candidate]
    paths = {'raw': None, 'parent': home / 'parents/UIEB.pt'}
    for label in candidates:
        weight = home / 'results/screen/UIEB' / f'{label}_R3_s42/best.pt'
        if sha256(weight) != results[label]['best_checkpoint_sha256']:
            raise ValueError(f'{label} weight digest mismatch')
        paths[label] = weight
    output = home / 'results/followup/duo'
    output.mkdir(parents=True, exist_ok=True)
    common = {'imgsz': 640, 'rect': False, 'conf': .001, 'iou': .7, 'half': False,
              'max_det': 300, 'verbose': False, 'device': device.index or 0, 'augment': False}
    report = {'detector_checkpoint_sha256': sha256(weights), 'annotation_sha256': sha256(ann),
              'count': len(images), 'split': 'DUO official test', 'detector_training_epochs': epochs,
              'detector_architecture': 'DUO-Task full including its own trained frontend',
              'parameters': common, 'ap_small_max_original_box_area': 32 ** 2,
              'methods': {}}
    root = detector_root / 'data/duo/images/test'
    for label, wp in paths.items():
        method_file = output / f'{label}_summary.json'
        signature = {'detector': report['detector_checkpoint_sha256'],
                     'annotation': report['annotation_sha256'], 'settings': common,
                     'enhancer': sha256(wp) if wp else None}
        if method_file.is_file():
            saved = json.loads(method_file.read_text(encoding='utf-8'))
            if saved['signature'] != signature:
                raise ValueError(f'{label} prior method used a different comparison protocol')
            report['methods'][label] = saved['metrics']
            continue
        model = load_checkpoint(wp, device)[0] if wp else None
        predictions, timing = [], []
        for n, row in enumerate(images):
            image = read_rgb(root / f'test_{row["id"]}.jpg')
            if image.size != (row['width'], row['height']):
                raise ValueError(f'DUO geometry changed for image ID {row["id"]}')
            x = to_tensor(image)
            begin = time.perf_counter()
            bgr = png(enhance(model, x, device))[:, :, ::-1].copy()
            model_out = yolo.predict(bgr, **common)[0]
            if n >= 20:
                timing.append((time.perf_counter() - begin) * 1000)
            for box in model_out.boxes.data.cpu().tolist():
                x1, y1, x2, y2, confidence, category = box
                predictions.append({'image_id': row['id'], 'category_id': classes[int(category)],
                                    'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': confidence})
        prediction = output / f'{label}_predictions.json'
        prediction.write_text(json.dumps(predictions, separators=(',', ':')), encoding='utf-8')
        dt = coco.loadRes(str(prediction))
        evaluator = COCOeval(coco, dt, 'bbox')
        evaluator.params.imgIds = [row['id'] for row in images]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        report['methods'][label] = {'enhancer_checkpoint_sha256': sha256(wp) if wp else None,
                                    'ap_50_95': float(evaluator.stats[0]),
                                    'ap50': float(evaluator.stats[1]), 'small_ap': float(evaluator.stats[3]),
                                    'recall_at_100': float(evaluator.stats[8]),
                                    'recall_small_at_100': float(evaluator.stats[9]),
                                    'enhancement_plus_detection_ms_p50_p95': np.quantile(timing, [.5, .95]).tolist()}
        write_json(method_file, {'signature': signature, 'metrics': report['methods'][label]})
        print(label, report['methods'][label], flush=True)
    write_json(output / 'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--detector-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    evaluate_detector(args.root, args.detector_root, args.data_root, torch.device(args.device))
