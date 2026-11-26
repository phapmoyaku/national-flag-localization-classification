import random

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.common.dataset import read_image
from src.common.files import atomic_target
from src.common.metrics import evaluate, rank
from .features import describe, windows
from .predict import WindowPredictor


def training_features(rows, classes, config, seed):
    rng = random.Random(seed)
    features, labels = [], []
    for row in rows:
        image = read_image(row.path)
        features.append(describe(image.crop(row.box), config))
        labels.append(row.label)
        pool = [box for box in windows(image.size, config)
                if foreground_fraction(box, row.box) <= config["max_flag_fraction"]]
        for box in rng.sample(pool, min(len(pool), config["negatives"])):
            features.append(describe(image.crop(box), config))
            labels.append(len(classes))
    if len(classes) not in labels:
        raise ValueError("Không lấy được mẫu nền. Kiểm tra bbox và thêm ảnh nguyên cảnh có nền.")
    return np.stack(features), np.asarray(labels)


def foreground_fraction(window, flag):
    # Fraction of the candidate covered by the flag. Reject small crops inside it.
    x0, y0, x1, y1 = window
    w = max(0, min(x1, flag[2]) - max(x0, flag[0]))
    h = max(0, min(y1, flag[3]) - max(y0, flag[1]))
    return w * h / ((x1 - x0) * (y1 - y0))


def select_model(features, labels, classes, validation, config, c_values, seed, path):
    history = []
    best = None
    for c in c_values:
        pipeline = make_pipeline(StandardScaler(), LinearSVC(C=c, class_weight="balanced",
                                 dual="auto", max_iter=10000, random_state=seed))
        pipeline.fit(features, labels)
        bundle = dict(pipeline=pipeline, classes=classes, config=config, C=c)
        scores, _ = evaluate(WindowPredictor(bundle), validation, classes)
        history.append({"C": c, **scores})
        print(history[-1], flush=True)
        if best is None or rank(scores) > best:
            best = rank(scores)
            with atomic_target(path) as temporary:
                joblib.dump(bundle, temporary, compress=3)
    return history
