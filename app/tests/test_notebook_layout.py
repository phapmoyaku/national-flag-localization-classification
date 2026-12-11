"""Check the final notebook structure and persisted outputs."""
import ast
import base64
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]

class NotebookLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads((ROOT / 'hog_hsv_svm/flag_recognition.ipynb').read_text(encoding='utf-8'))['cells']

    def test_eight_subjects_and_three_preparation_cells(self):
        headings, preparation, part = [], [], None
        for cell in self.cells:
            match = re.match(r'# Phần (\d+) —', ''.join(cell['source']))
            if match:
                part = int(match[1]); headings.append(part)
            if part == 1 and cell['cell_type'] == 'code':
                preparation.append(cell)
        self.assertEqual(headings, list(range(1, 9)))
        self.assertEqual(len(preparation), 3)

    def test_plain_python_and_final_names(self):
        for cell in self.cells:
            source = ''.join(cell['source'])
            for term in ('_hog_register', '%%hog_module', '_HogSourceReads'):
                self.assertNotIn(term, source)
            self.assertFalse(cell.get('metadata', {}).get('embedded_module'))
            self.assertIsNone(re.search(r'\bv[234]\b|runtime_v', source))
            self.assertNotIn('\ufffd', source)
            if cell['cell_type'] == 'code':
                ast.parse(source)
                self.assertLessEqual(len(source.splitlines()), 120)
            else:
                self.assertNotIn('?', source)

    def test_execution_and_five_embedded_figures(self):
        code = [c for c in self.cells if c['cell_type'] == 'code']
        self.assertEqual([c['execution_count'] for c in code], list(range(1, len(code) + 1)))
        images = []
        for cell in code:
            for output in cell['outputs']:
                self.assertNotEqual(output['output_type'], 'error')
                if 'image/png' in output.get('data', {}):
                    images.append(base64.b64decode(output['data']['image/png']))
        self.assertEqual(len(images), 5)
        self.assertTrue(all(data.startswith(b'\x89PNG\r\n\x1a\n') for data in images))

    def test_scene_uses_background_and_predicted_crop(self):
        cell = next(c for c in self.cells if c['id'] == 'localization-demo')
        source = ''.join(cell['source'])
        self.assertIn('detect(sample_image)', source)
        self.assertIn("crop_flag(sample_image, scene_result['bbox'])", source)
        self.assertLess(source.index('detect(sample_image)'), source.index('sample_truth ='))
        output = ''.join(''.join(o.get('text', [])) for o in cell['outputs'])
        self.assertIn('Malaysia', output)
        self.assertIn('0.7199', output)

    def test_training_is_visible_inside_notebook(self):
        source = '\n'.join(''.join(c['source']) for c in self.cells if c['cell_type'] == 'code')
        self.assertNotIn('from scripts.train_country import', source)
        self.assertNotIn('train_country()', source)
        self.assertNotIn('from scripts.', source)
        self.assertIn('def prepare_country_views():', source)
        self.assertIn('def select_country():', source)
        self.assertIn('def benchmark_country():', source)
        self.assertIn('svm.fit(z,y)', source)
        self.assertIn('cv2.warpPerspective', source)
        self.assertIn('pre.transform', source)
