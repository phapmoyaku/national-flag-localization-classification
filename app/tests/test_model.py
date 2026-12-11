"""Acceptance cases for the final flag recognition model."""
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import app

class FinalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier=ROOT/'models/flag_classifier.joblib'
        cls.localizer=ROOT/'models/flag_localizer.joblib'

    def infer(self,image,mode=app.HOG_INPUT_SCENE):
        result=app._run_hog_inference(image,{},str(self.classifier),str(self.localizer),mode)
        self.assertTrue(result['ok'],result['status'])
        return result

    def test_final_models_are_defaults(self):
        self.assertEqual(app.find_hog_classifier_files()[0],'models/flag_classifier.joblib')
        self.assertEqual(app.find_hog_localizer_files()[0],'models/flag_localizer.joblib')

    def test_backlit_scene_at_five_sizes_and_two_resampling_methods(self):
        with Image.open(ROOT/'tests/fixtures/vietnam_backlit.png') as source:original=source.convert('RGB')
        for method in ('area','lanczos'):
            for width in (339,480,678,1024,1356):
                with self.subTest(method=method,width=width):
                    height=round(original.height*width/original.width)
                    if method=='area':image=Image.fromarray(cv2.resize(np.array(original),(width,height),interpolation=cv2.INTER_AREA))
                    else:image=original.resize((width,height),Image.Resampling.LANCZOS)
                    result=self.infer(image)
                    self.assertTrue(result['detected']);self.assertEqual(result['top_class'],'Vietnam')
                    gt=np.array([260,98,391,221])*np.array([width/original.width,height/original.height]*2)
                    self.assertGreaterEqual(float(app._bbox_iou_many(gt,[result['bbox_px']])[0]),.5)

    def test_reference_flags_in_both_input_modes(self):
        for path in (ROOT/'flag_images').glob('*.webp'):
            with Image.open(path) as source:image=source.convert('RGB')
            for mode in (app.HOG_INPUT_SCENE,app.HOG_INPUT_CROPPED):
                with self.subTest(flag=path.stem,mode=mode):
                    result=self.infer(image,mode)
                    self.assertTrue(result['detected']);self.assertEqual(result['top_class'],path.stem)

    def test_blank_backgrounds_do_not_force_a_country(self):
        for color in ('white','black','gray','red','green','blue'):
            with self.subTest(color=color):
                result=self.infer(Image.new('RGB',(256,192),color))
                self.assertFalse(result['detected']);self.assertEqual(result['label_dict'],{})
                self.assertNotIn('top_class',result)
                self.assertIn('SVM cờ/nền',result['summary_html'])

    def test_thailand_scene_at_five_sizes_and_two_resampling_methods(self):
        with Image.open(ROOT/'tests/fixtures/thailand_waving_sky.png') as source:original=source.convert('RGB')
        for method in ('area','lanczos'):
            for width in (281,411,563,750,1126):
                with self.subTest(method=method,width=width):
                    height=round(original.height*width/original.width)
                    if method=='area':image=Image.fromarray(cv2.resize(np.array(original),(width,height),interpolation=cv2.INTER_AREA))
                    else:image=original.resize((width,height),Image.Resampling.LANCZOS)
                    result=self.infer(image)
                    self.assertTrue(result['detected']);self.assertEqual(result['top_class'],'Thailand')
                    gt=np.array([170,228,512,513])*np.array([width/original.width,height/original.height]*2)
                    self.assertGreaterEqual(float(app._bbox_iou_many(gt,[result['bbox_px']])[0]),.5)

    def test_thailand_annotated_crop_uses_the_country_classifier(self):
        with Image.open(ROOT/'tests/fixtures/thailand_waving_sky.png') as source:
            image=source.convert('RGB').crop((170,228,512,513))
        result=self.infer(image,app.HOG_INPUT_CROPPED)
        self.assertEqual(result['top_class'],'Thailand')

    def test_myanmar_at_five_sizes_and_two_resampling_methods(self):
        with Image.open(ROOT/'tests/fixtures/myanmar_vertical_scene.png') as source:original=source.convert('RGB')
        for method in ('area','lanczos'):
            for width in (320,480,640,960,1280):
                with self.subTest(method=method,width=width):
                    if method=='area':image=Image.fromarray(cv2.resize(np.array(original),(width,width),interpolation=cv2.INTER_AREA))
                    else:image=original.resize((width,width),Image.Resampling.LANCZOS)
                    result=self.infer(image)
                    self.assertTrue(result['detected']);self.assertEqual(result['top_class'],'Myanmar')
                    gt=np.array([590,100,1130,1280])*width/1280
                    self.assertGreaterEqual(float(app._bbox_iou_many(gt,[result['bbox_px']])[0]),.5)

    def test_myanmar_flag_crop_is_classified_directly(self):
        with Image.open(ROOT/'tests/fixtures/myanmar_vertical_scene.png') as source:image=source.convert('RGB').crop((568,136,1141,1280))
        result=self.infer(image,app.HOG_INPUT_CROPPED)
        self.assertEqual(result['top_class'],'Myanmar')
