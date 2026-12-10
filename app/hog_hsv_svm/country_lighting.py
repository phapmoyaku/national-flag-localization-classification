"""Two photometric views for the trained HOG/HSV country SVM.

The second view suppresses background and lifts shadows. A country-independent
margin gate keeps the original view unless its SVM score improves. No labels or
fixture coordinates are read at inference time.
"""
import cv2
import numpy as np

from . import features as rt


def foreground_gamma(image, gamma=.7, max_side=576, min_portrait_ratio=1.5):
    h,w=image.shape[:2]
    # Upright narrow crops contain strong perspective distortion and large
    # corner backgrounds. Preserve ordinary landscape flag representations.
    if h/max(w,1)<min_portrait_ratio:return image
    if min(h,w)<12:return image
    scale=min(1.,max_side/max(h,w))
    small=cv2.resize(image,(max(12,round(w*scale)),max(12,round(h*scale))),interpolation=cv2.INTER_AREA)
    h,w=small.shape[:2];border=max(1,min(8,min(h,w)//10))
    mask=np.zeros((h,w),np.uint8)
    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
    cv2.setRNGSeed(42)
    try:cv2.grabCut(small,mask,(border,border,w-2*border,h-2*border),bg,fg,5,cv2.GC_INIT_WITH_RECT)
    except cv2.error:return image
    keep=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)
    if not .1<float(keep.mean())<.98:return image
    normalized=np.clip(255*np.power(small.astype(np.float32)/255.,gamma),0,255).astype(np.uint8)
    normalized[~keep]=np.median(normalized[keep],axis=0)
    return normalized


def features(image,config):
    cfg=dict(config);view_cfg=cfg.pop('country_preprocessing',{})
    base=rt.extract_hog_hsv_features(image,cfg)
    normalized=foreground_gamma(image,gamma=view_cfg.get('gamma',.7),max_side=view_cfg.get('max_side',576),
        min_portrait_ratio=view_cfg.get('min_portrait_ratio',1.5))
    if normalized is image:return np.concatenate([base,base])
    return np.concatenate([base,rt.extract_hog_hsv_features(normalized,cfg)])


class LightingViewSVM:
    def __init__(self,base,min_gain=0.,max_base_margin=0.):
        self.base=base;self.min_gain=min_gain;self.max_base_margin=max_base_margin
        self.classes_=base.classes_

    def decision_function(self,x):
        x=np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=23976:raise ValueError('LightingViewSVM requires two 11988-dimensional HOG/HSV views')
        original=self.base.decision_function(x[:,:11988]);enhanced=self.base.decision_function(x[:,11988:])
        use=(original.max(axis=1)<self.max_base_margin)&(enhanced.max(axis=1)>=original.max(axis=1)+self.min_gain)
        return np.where(use[:,None],enhanced,original)

    def predict(self,x):
        return self.classes_[np.argmax(self.decision_function(x),axis=1)]
