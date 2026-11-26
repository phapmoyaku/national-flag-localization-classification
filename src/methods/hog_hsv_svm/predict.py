from itertools import islice

import joblib
import numpy as np

from src.common.bbox import Prediction
from .features import describe, windows


class WindowPredictor:
    def __init__(self, bundle):
        self.config = bundle["config"]
        self.classes = bundle["classes"]
        self.svm = bundle["pipeline"]

    def __call__(self, image):
        candidates = iter(windows(image.size, self.config))
        best = None
        while batch := list(islice(candidates, 64)):
            features = [describe(image.crop(box), self.config) for box in batch]
            scores = self.svm.decision_function(features)
            # Country indices are 0..K-1, background is K (last column).
            margins = scores[:, :-1] - scores[:, -1:]
            row, label = np.unravel_index(np.argmax(margins), margins.shape)
            score = float(margins[row, label])
            if best is None or score > best.score:
                class_scores = dict(zip(self.classes, margins[row].tolist()))
                best = Prediction(self.classes[label], batch[row], score, "svm_margin", class_scores)
        return best


def load_predictor(path):
    return WindowPredictor(joblib.load(path))
