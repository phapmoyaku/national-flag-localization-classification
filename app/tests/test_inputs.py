"""Reject a changed dataset before reusing frozen training features."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hog_hsv_svm.workflow import validate_inputs


class InputTests(unittest.TestCase):
    def test_changed_dataset_cannot_reuse_cache(self):
        with self.assertRaisesRegex(ValueError, 'Dataset changed'):
            validate_inputs('different-dataset')

    def test_original_dataset_and_frozen_assets_are_valid(self):
        saved = json.loads((ROOT / 'reports/baseline/cache_provenance.json').read_text(encoding='utf-8'))
        validate_inputs(saved['dataset_sha256'])
