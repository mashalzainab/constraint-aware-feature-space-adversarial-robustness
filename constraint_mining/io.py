"""Strict input readers; no implicit casting or row reordering."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def read_config(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    assert set(cfg['populations']) == {'benign', 'malware', 'transformed', 'nonfunctional'}
    assert abs(sum(cfg['splits'].values()) - 1) < 1e-9
    assert all(v > 0 for v in cfg['splits'].values())
    return cfg


def file_sha256(path, block=4 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def read_features(spec, dimension):
    path = Path(spec['features'])
    if spec['format'] == 'npy':
        x = np.load(path, mmap_mode='r', allow_pickle=False)
    elif spec['format'] == 'memmap':
        dtype = np.dtype(spec.get('dtype', 'float32'))
        rows = int(spec['rows'])
        expected = rows * dimension * dtype.itemsize
        if path.stat().st_size != expected:
            raise ValueError(f'{path}: {path.stat().st_size} bytes, expected {expected}')
        x = np.memmap(path, dtype=dtype, mode='r', shape=(rows, dimension))
    else:
        raise ValueError('Only npy and memmap are supported')
    if x.ndim != 2 or x.shape[1] != dimension:
        raise ValueError(f'{path}: expected (*,{dimension}), got {x.shape}')
    return x


def read_labels(spec, expected_rows):
    if 'labels' not in spec:
        return None
    p = Path(spec['labels'])
    if p.suffix == '.npy':
        y = np.load(p, mmap_mode='r', allow_pickle=False)
    else:
        y = np.memmap(p, dtype=spec.get('labels_dtype', 'int64'), mode='r', shape=(expected_rows,))
    if len(y) != expected_rows:
        raise ValueError('Label and feature row counts differ')
    return y


def read_metadata(spec, n):
    if 'metadata' not in spec:
        if spec.get('required_metadata'):
            raise ValueError('Missing required metadata CSV')
        return None
    with open(spec['metadata'], newline='') as file:
        reader = csv.DictReader(file)
        required = set(spec.get('required_metadata', []))
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'Metadata lacks columns {required - set(reader.fieldnames or [])}')
        rows = list(reader)
    if len(rows) != n:
        raise ValueError(f'Metadata rows {len(rows)} != feature rows {n}')
    return rows


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def write_csv(path, rows, columns):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
