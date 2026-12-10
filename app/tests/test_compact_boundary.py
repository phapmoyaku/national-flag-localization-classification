"""Regression for the user photo and conservative trimming of background borders."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image
import app


class CompactBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier=app.find_hog_classifier_files()[0]
        cls.localizer=app.find_hog_localizer_files()[0]
        cls.source=Image.open(ROOT/'tests/fixtures/vietnam_waving_sky.png').convert('RGB')

    def test_tight_box_and_correct_country_at_five_sizes_with_two_resamplers(self):
        for method in ('area','lanczos'):
            for width in (430,640,860,1024,1720):
                with self.subTest(method=method,width=width):
                    height=round(self.source.height*width/self.source.width)
                    if method=='area':image=Image.fromarray(cv2.resize(np.array(self.source),(width,height),interpolation=cv2.INTER_AREA))
                    else:image=self.source.resize((width,height),Image.Resampling.LANCZOS)
                    result=app._run_hog_inference(image,{},self.classifier,self.localizer,app.HOG_INPUT_SCENE)
                    self.assertTrue(result['ok']);self.assertTrue(result['detected'])
                    self.assertEqual(result['top_class'],'Vietnam')
                    reference=np.array([8,0,542,356])*np.array([width/860,height/484]*2)
                    overlap=float(app._bbox_iou_many(reference,[result['bbox_px']])[0])
                    self.assertGreaterEqual(overlap,.93)
                    self.assertLessEqual(result['bbox_px'][3],370*height/484)

    def test_refinement_is_checked_by_the_foreground_svm(self):
        detector,_=app.load_hog_localizer(self.localizer)
        image=cv2.cvtColor(np.array(self.source),cv2.COLOR_RGB2BGR)
        result=detector.detect(image)
        self.assertTrue(result['boundary_tightened'])
        self.assertGreaterEqual(result['foreground_margin'],detector.bundle.get('min_margin',0.))
        self.assertGreaterEqual(result['tightening_evidence']['background_agreement'],.9)
        self.assertLessEqual(result['tightening_evidence']['retained_area'],.8)

    def test_uniform_flags_and_stripes_are_not_cropped_to_one_band(self):
        runtime=app._hog_get_module('hog_hsv_svm.localization')
        for colors in [((0,0,255),(255,255,255)),((0,0,255),(255,255,255),(255,0,0)),((0,0,255),(0,255,255),(0,255,0))]:
            image=np.zeros((180,270,3),np.uint8)
            for i,color in enumerate(colors):image[i*180//len(colors):(i+1)*180//len(colors)]=color
            self.assertEqual(runtime.compact_boundary_candidates(image,[0,0,270,180]),[])

    def test_released_model_files_match_manifest(self):
            manifest=json.loads((ROOT/'reports/model_manifest.json').read_text(encoding='utf-8'))
            for name,expected in manifest['models'].items():
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),expected)


if __name__=='__main__':unittest.main(verbosity=2)
