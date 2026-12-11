"""Train country SVM views using only original TRAIN annotations.

Add generic shadow, foreground and perspective examples. No user photograph or
validation/test label is used by fitting. Selection is a separate operation.
"""
from pathlib import Path
import csv,hashlib,io,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from hog_hsv_svm import features as rt
from hog_hsv_svm import country_lighting as lighting


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    # Avoid Windows native allocation dialogs; propagate failures to the runner.
    import ctypes
    (ctypes.windll.kernel32.SetErrorMode(3) if hasattr(ctypes,'windll') else None)
    digest=hashlib.sha256(Path(__file__).read_bytes()+Path(lighting.__file__).read_bytes()).hexdigest()[:12]
    out=ROOT/'reports/training';out.mkdir(parents=True,exist_ok=True)
    base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
    canonical={s.lower():s for s in base['classes']};dataset=dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('train/_annotations.csv').decode('utf-8-sig'))))
    path=out/'augmented_train.npz'
    if path.exists():
        with np.load(path) as saved:extra=saved['features'];extra_y=saved['labels']
    else:
        features=[];labels=[];rng=np.random.default_rng(582);start=time.perf_counter()
        for i,r in enumerate(records):
            image=cv2.imdecode(np.frombuffer(data.read('train/'+r['filename']),np.uint8),cv2.IMREAD_COLOR)
            x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')];crop=image[y:t,x:z]
            # Foreground normalization is fitted alongside untouched old samples.
            changed=lighting.foreground_gamma(crop)
            features.append(rt.extract_hog_hsv_features(changed,cfg));labels.append(canonical[r['class'].lower()])
            # A slanted fabric view: retained full quadrilateral, shadows and
            # channel gains; identical sampling rules for all eleven countries.
            source=cv2.resize(crop,(192,144),interpolation=cv2.INTER_AREA)
            for _ in range(2):
                rotated=np.ascontiguousarray(np.rot90(source,int(rng.integers(0,4))))
                rotated=cv2.resize(rotated,(192,144),interpolation=cv2.INTER_AREA)
                gains=np.exp(rng.normal(0,.18,3));gamma=rng.uniform(.65,1.5)
                cast=np.clip(255*np.power(np.clip(rotated.astype(float)*gains,0,255)/255.,gamma),0,255).astype(np.uint8)
                quad=np.array([[rng.uniform(0,55),rng.uniform(0,30)],
                    [rng.uniform(135,191),rng.uniform(0,45)],
                    [rng.uniform(135,191),rng.uniform(100,143)],
                    [rng.uniform(0,55),rng.uniform(100,143)]],np.float32)
                matrix=cv2.getPerspectiveTransform(np.array([[0,0],[191,0],[191,143],[0,143]],np.float32),quad)
                fill=tuple(float(v) for v in np.median(cast.reshape(-1,3),axis=0))
                warped=cv2.warpPerspective(cast,matrix,(192,144),borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
                features.append(rt.extract_hog_hsv_features(warped,cfg));labels.append(canonical[r['class'].lower()])
            if (i+1)%200==0:print('TRAIN',i+1,'/',len(records),'seconds',round(time.perf_counter()-start),flush=True)
        extra=np.stack(features);extra_y=np.array(labels);np.savez(path,features=extra,labels=extra_y)
    old_y=np.load(ROOT/'cache/baseline/train_country.npy');indices=np.flatnonzero(old_y!='')
    old_x=np.load(ROOT/'cache/baseline/train_X.npy',mmap_mode='r');pre=base['pipeline'].named_steps['features']
    total=len(indices)+len(extra);z=np.empty((total,10938),np.float32)
    for start in range(0,len(indices),256):
        b=pre.transform(old_x[indices[start:start+256]]);z[start:start+len(b)]=b
    for start in range(0,len(extra),256):
        b=pre.transform(extra[start:start+256]);z[len(indices)+start:len(indices)+start+len(b)]=b
    y=np.r_[old_y[indices],extra_y]
    for C in (.05,.1):
        model_path=out/f'country_C{C}.joblib'
        if model_path.exists():continue
        print('FIT country',C,'rows',len(y),flush=True)
        svm=LinearSVC(C=C,class_weight='balanced',dual='auto',tol=.001,max_iter=6000,random_state=582)
        svm.fit(z,y);joblib.dump(Pipeline([('features',pre),('svm',svm)]),model_path)
    provenance=dict(train_annotations=len(records),original_train_samples=len(indices),added_train_samples=len(extra),
        total_samples=total,user_images_used_for_fitting=False,validation_used_for_fitting=False,test_used_for_fitting=False,
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),seed=582)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    (ROOT/'reports/training/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT))),indent=2))
    print('TRAIN completed',out,flush=True)


if __name__=='__main__':main()
