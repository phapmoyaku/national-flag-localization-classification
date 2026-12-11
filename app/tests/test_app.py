"""Regression checks against the saved training artifacts (no fitting on test data)."""
import ast
import csv
import json
import hashlib
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app
from hog_hsv_svm import features as feature_ops


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These checks preserve the original published classifier's results.
        cls.clf_path = str(ROOT / 'models/flag_classifier.joblib')
        cls.loc_path = str(ROOT / 'models/flag_localizer.joblib')
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cls.pipeline, _, cls.cfg, _ = app.load_hog_classifier(cls.clf_path)

    def test_application_imports_conventional_model_modules(self):
            self.assertTrue((ROOT / 'hog_hsv_svm/features.py').is_file())
            self.assertTrue((ROOT / 'hog_hsv_svm/localization.py').is_file())
            source = (ROOT / 'app.py').read_text(encoding='utf-8')
            self.assertNotIn('_load_hog_runtime_from_notebook', source)
            self.assertEqual(app.find_hog_classifier_files()[0], 'models/flag_classifier.joblib')
            self.assertEqual(app.find_hog_localizer_files()[0], 'models/flag_localizer.joblib')

    def test_validation_crop_predictions_remain_accurate(self):
            with np.load(ROOT / 'reports/evaluation/val_crop.npz') as data:
                predictions = self.pipeline.predict(data['features'])
                self.assertEqual(len(predictions), 200)
                self.assertEqual(int((predictions == data['target']).sum()), 183)

    def test_shared_features_match_application_scalar_formula(self):
        scalar_config = {key: value for key, value in self.cfg.items() if key != 'country_preprocessing'}
        for path in (ROOT / 'flag_images').glob('*.webp'):
            image = cv2.imread(str(path))
            with self.subTest(flag=path.stem):
                np.testing.assert_array_equal(app.extract_hog_hsv_features(image, scalar_config),
                                              feature_ops.extract_hog_hsv_features(image, scalar_config))
                np.testing.assert_array_equal(app.extract_hog_hsv_features(image, self.cfg),
                                              app.country_portrait_features.features(image, self.cfg))

    def test_optimized_localizer_features_match_reference_for_batches(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (100, 160, 3), dtype=np.uint8)
        boxes = [(int(x), int(y), int(x + 50), int(y + 40))
                 for x, y in rng.integers(0, 50, (70, 2))]
        expected = np.stack([app._localization_features(image[y1:y2, x1:x2])
                             for x1, y1, x2, y2 in boxes])
        np.testing.assert_allclose(app._window_feature_matrix(image, boxes), expected,
                                   rtol=1e-5, atol=1e-7)

    def test_batch_features_preserve_the_scalar_formula(self):
        rng=np.random.default_rng(17)
        image=rng.integers(0,256,(120,180,3),dtype=np.uint8)
        boxes=[(int(x),int(y),int(x+55),int(y+40)) for x,y in rng.integers(0,60,(12,2))]
        scalar_config = {key: value for key, value in self.cfg.items() if key != 'country_preprocessing'}
        for cfg in (scalar_config,{**scalar_config,'hue_min_s':60}):
            expected=np.stack([app.extract_hog_hsv_features(image[y1:y2,x1:x2],cfg)
                               for x1,y1,x2,y2 in boxes])
            np.testing.assert_array_equal(feature_ops.candidate_features(image,boxes,cfg),expected)
        self.assertEqual(feature_ops.candidate_features(image,[],scalar_config).shape,(0,11988))

    def test_cropped_mode_all_reference_flags_without_localizer(self):
        for path in (ROOT / "flag_images").glob("*.webp"):
            with self.subTest(flag=path.stem), Image.open(path) as image:
                with patch.object(app, "load_hog_localizer", side_effect=AssertionError("must not load Loc")):
                    result = app._run_hog_inference(image.convert("RGB"), {}, self.clf_path,
                                                    None, app.HOG_INPUT_CROPPED)
                self.assertTrue(result["ok"], result["status"])
                self.assertEqual(result["top_class"], path.stem)
                self.assertIsNone(result["loc_score"])
                self.assertEqual(result["bbox_px"], (0, 0, *image.size))
                self.assertEqual(result["crop_image"].size, image.size)
                self.assertAlmostEqual(sum(result["label_dict"].values()), 1.0)

    def test_clear_and_mode_events_have_correct_output_count(self):
        outputs = app.run_selected_method(app.METHOD_HOG, None, None, self.clf_path, None,
                                           {"hog": {"old": True}}, app.HOG_INPUT_CROPPED)
        self.assertEqual(len(outputs), 16)
        self.assertEqual(outputs[14], {"resnet": None, "hog": None})
        self.assertIsNone(outputs[15])
        self.assertNotIn("Thiếu", outputs[13])

    def test_new_image_invalidates_other_model_comparison(self):
        with Image.open(ROOT / "flag_images/Thailand.webp") as image:
            result = app.run_selected_method(
                app.METHOD_HOG, image, None, self.clf_path, None,
                {"image_key": "old-image", "resnet": {"stale": True}}, app.HOG_INPUT_CROPPED)
        self.assertEqual(len(result), 16)
        self.assertIsNone(result[14]["resnet"])
        self.assertEqual(result[14]["hog"]["top_class"], "Thailand")
        self.assertIn("Không dùng Loc", result[0])

    def test_exif_orientation_applied_before_processing(self):
        image = Image.new("RGB", (24, 16), "red")
        image.getexif()[274] = 6
        result = app.run_selected_method(app.METHOD_HOG, image, None, self.clf_path, None,
                                         None, app.HOG_INPUT_CROPPED)
        self.assertEqual(result[15].size, (16, 24))

    def test_inference_failure_is_readable_and_clears_crop(self):
        with patch.object(app.country_portrait_features, "features", side_effect=ValueError("bad features")):
            result = app._run_hog_inference(Image.new("RGB", (32, 32)), {}, self.clf_path,
                                            None, app.HOG_INPUT_CROPPED)
        self.assertFalse(result["ok"])
        self.assertIn("bad features", result["status"])
        self.assertIsNone(result["crop_image"])
        self.assertEqual(result["label_dict"], {})

    def test_transparent_background_uses_white_and_keeps_opaque_pixels(self):
        image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        image.putpixel((3, 4), (255, 0, 0, 255))
        prepared = app.prepare_input_image(image)
        self.assertEqual(prepared.mode, "RGB")
        self.assertEqual(prepared.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(prepared.getpixel((3, 4)), (255, 0, 0))

    def test_scene_crop_disagreement_is_explained_without_overriding_prediction(self):
        class Localizer:
            def detect(self, image):
                return {"bbox": [690, 39, 930, 170], "localization_score": .754, "detected": True}
        with Image.open(ROOT / "flag_images/Thailand.webp") as image:
            with patch.object(app, "load_hog_localizer", return_value=(Localizer(), "test")):
                result = app._run_hog_inference(image.convert("RGB"), {}, self.clf_path,
                                                self.loc_path, app.HOG_INPUT_SCENE)
        self.assertTrue(result["ok"], result["status"])
        self.assertEqual(result["top_class"], "Indonesia")
        self.assertEqual(result["full_frame_class"], "Thailand")
        self.assertIn("Cần kiểm tra vùng cắt", result["summary_html"])

    def test_tiny_image_and_missing_classifier_do_not_crash(self):
        for image, classifier in [(Image.new("RGB", (1, 1)), self.clf_path),
                                  (Image.new("RGB", (32, 32)), None)]:
            with self.subTest(size=image.size):
                result = app._run_hog_inference(image, {}, classifier, None, app.HOG_INPUT_CROPPED)
                self.assertFalse(result["ok"])
                self.assertEqual(result["table_rows"], [])

    def test_binary_svm_keeps_predict_instead_of_fabricated_100_percent(self):
        class BinaryModel:
            classes_ = np.array(["a", "b"])
            def predict(self, x): return np.array(["b"])
            def decision_function(self, x): return np.array([0.1])
        ranked = app.rank_svm_predictions(BinaryModel(), np.zeros((1, 2)))
        self.assertEqual(ranked[0][0], "b")
        self.assertTrue(0.5 < ranked[0][1] < 0.6)

    def test_invalid_svm_scores_are_rejected(self):
        class InvalidModel:
            classes_ = np.array(["a", "b"])
            def predict(self, x): return np.array(["b"])
            def decision_function(self, x): return np.array([np.nan])
        with self.assertRaises(ValueError):
            app.rank_svm_predictions(InvalidModel(), np.zeros((1, 2)))

    def test_no_localization_windows_returns_no_detection(self):
        localizer = app.HogFlagLocalizer()
        localizer.foreground = object()
        with patch.object(app, "_generate_localization_windows", return_value=[]):
            result = localizer.detect(np.zeros((8, 200, 3), dtype=np.uint8))
        self.assertFalse(result["detected"])
        self.assertEqual(result["localization_score"], 0)

    def test_scene_without_detection_does_not_force_country_prediction(self):
        class NoDetection:
            def detect(self, image):
                return {"bbox": [0, 0, 32, 32], "localization_score": .1, "detected": False}
        with patch.object(app, "load_hog_localizer", return_value=(NoDetection(), "test")):
            result = app._run_hog_inference(Image.new("RGB", (32, 32)), {}, self.clf_path,
                                            self.loc_path, app.HOG_INPUT_SCENE)
        self.assertTrue(result["ok"])
        self.assertFalse(result["detected"])
        self.assertEqual(result["label_dict"], {})
        summary = app._render_comparison_html(hog_res=app._compact_compare_entry(result))
        self.assertIn("Không phát hiện cờ", summary)

    def test_gradio_builds_and_serializes_all_inference_events(self):
        ui = app.build_ui()
        events = [fn for fn in ui.fns.values() if fn.fn in
                  (app.run_selected_method, app.on_new_image_upload)]
        self.assertEqual(len(events), 4)
        for fn in events:
            self.assertEqual(len(fn.inputs), 7)
            self.assertEqual(len(fn.outputs), 16)
            self.assertEqual(fn.concurrency_id, "flag-inference")
            self.assertEqual(fn.concurrency_limit, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
