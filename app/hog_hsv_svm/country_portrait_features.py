"""Resolution-consistent HOG/HSV views for portrait flag photographs."""
import cv2
import numpy as np
from . import features as rt
from .country_lighting import foreground_gamma


def features(image,config):
    cfg=dict(config);view=cfg.pop('country_preprocessing',{})
    base=rt.extract_hog_hsv_features(image,cfg)
    h,w=image.shape[:2];ratio=view.get('min_portrait_ratio',1.5)
    if min(h,w)<12 or h/max(w,1)<ratio:return np.concatenate([base,base])
    # GrabCut's border and neighborhoods must represent the same geometry at
    # every input resolution, including photos smaller than the working size.
    side=view.get('max_side',576);scale=side/max(h,w)
    canonical=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)
    normalized=foreground_gamma(canonical,gamma=view.get('gamma',.7),max_side=side,min_portrait_ratio=ratio)
    if normalized is canonical:return np.concatenate([base,base])
    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])
