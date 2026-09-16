"""Cache real CNN predictions in a TensorFlow-only environment; no labels read.

Run this file directly when TensorFlow and astronomy dependencies live in
different environments. The output directory must be new to prevent stale runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-centers', type=int)
    parser.add_argument('--orientations-per-center', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20260913)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    rows = list(csv.DictReader((args.data_root/f'{args.split}_manifest.csv').open()))
    rows = sorted((r for r in rows if r['cut_type'] == 'deployment_grid_standardized'),
                  key=lambda r: (r['galaxy'], r['filename']))
    if not rows:
        raise ValueError('no blind deployment rows')
    selection = 'all deployment_grid_standardized cuts; no label filtering'
    if args.max_centers is not None:
        size = args.orientations_per_center
        if size < 1 or args.max_centers < 1 or len(rows) % size:
            raise ValueError('invalid grouped-center sampling dimensions')
        indices = np.sort(np.random.default_rng(args.seed).choice(len(rows)//size,
                          min(args.max_centers,len(rows)//size),replace=False))
        rows = [r for i in indices for r in rows[i*size:(i+1)*size]]
        for start in range(0,len(rows),size):
            metas = [json.loads(Path(r['metadata_path']).read_text()) for r in rows[start:start+size]]
            if not all(np.allclose(m['pv_cut_center_pix'],metas[0]['pv_cut_center_pix']) for m in metas):
                raise ValueError('consecutive rows do not share a center')
            if len({m['pv_cut_angle_deg'] for m in metas}) != size:
                raise ValueError('duplicate orientation in center group')
        selection = f'{len(indices)} uniformly sampled blind centers, {size} orientations each, seed={args.seed}; no catalog selection'
    args.output.mkdir(parents=True, exist_ok=False)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf.keras.models.load_model(args.model, compile=False)
    manifest = []
    start = perf_counter()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset+args.batch_size]
        arrays = []
        for row in batch:
            raw = np.load(row['image_path'])
            if raw.shape != (96, 256):
                raise ValueError(f'unexpected PV shape {raw.shape}')
            finite = raw[np.isfinite(raw)]
            normalized = (raw-finite.mean())/(finite.std()+1e-6) if finite.size else raw
            arrays.append(np.nan_to_num(normalized, nan=0., posinf=0., neginf=0.).astype('float32'))
        predictions = model(np.stack(arrays)[..., None], training=False).numpy()[..., 0]
        for index, (row, probability) in enumerate(zip(batch, predictions), offset):
            probability_name = f'prob-{index:05d}.npy'
            np.save(args.output/probability_name, probability)
            manifest.append({**row, 'probability_file': probability_name,
                             'pv_sha256': hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()})
        print(f'predicted {min(offset+len(batch),len(rows))}/{len(rows)}', flush=True)
    document = {
        'model': str(args.model.resolve()),
        'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
        'tensorflow_version': tf.__version__, 'devices': [str(x) for x in tf.config.list_physical_devices()],
        'data_root': str(args.data_root.resolve()), 'split': args.split,
        'selection': selection,
        'normalization': 'finite per-PV zscore, sigma + 1e-6',
        'wall_seconds': perf_counter()-start, 'rows': manifest,
    }
    (args.output/'manifest.json').write_text(json.dumps(document, indent=2, allow_nan=False))
    print(json.dumps({k:v for k,v in document.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
