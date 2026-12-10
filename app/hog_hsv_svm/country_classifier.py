"""An original country SVM with a separately trained portrait-lighting view."""
import numpy as np


class AdaptedLightingSVM:
    def __init__(self,base,enhanced,min_gain=0.,max_base_margin=0.):
        if not np.array_equal(base.classes_,enhanced.classes_):raise ValueError('Country classes differ between trained SVMs')
        self.base=base;self.enhanced=enhanced;self.min_gain=min_gain;self.max_base_margin=max_base_margin
        self.classes_=base.classes_;self.n_features_in_=23976

    def decision_function(self,x):
        x=np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=self.n_features_in_:raise ValueError('Country classifier requires two HOG/HSV views')
        original=self.base.decision_function(x[:,:11988]);normalized=self.enhanced.decision_function(x[:,11988:])
        changed=np.any(x[:,:11988]!=x[:,11988:],axis=1)
        use=changed&(original.max(axis=1)<self.max_base_margin)&(normalized.max(axis=1)>=original.max(axis=1)+self.min_gain)
        return np.where(use[:,None],normalized,original)

    def predict(self,x):return self.classes_[np.argmax(self.decision_function(x),axis=1)]
