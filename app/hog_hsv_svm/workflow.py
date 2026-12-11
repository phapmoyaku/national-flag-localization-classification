"""Shared paths and input checks for the final flag recognition workflow."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dataset_path():
    candidate = ROOT.parent / 'test.v1i.tensorflow.zip'
    if not candidate.is_file():
        candidate = Path.home() / 'Downloads/test.v1i.tensorflow.zip'
    result = Path(os.environ.get('FLAG_DATASET', str(candidate)))
    if not result.is_file():
        raise FileNotFoundError(f'Dataset ZIP not found: {result}. Set FLAG_DATASET.')
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(dataset_sha):
    provenance = json.loads((ROOT / 'reports/baseline/cache_provenance.json').read_text(encoding='utf-8'))
    if provenance['dataset_sha256'] != dataset_sha:
        raise ValueError('Dataset changed: existing training caches cannot be reused.')
    manifest = json.loads((ROOT / 'reports/model_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['training_assets'].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f'Frozen training input changed: {name}')


def crop_flag(image, bbox):
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]
