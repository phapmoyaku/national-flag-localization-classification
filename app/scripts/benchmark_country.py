"""Evaluate the previously used test benchmark only after locking selection."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from threadpoolctl import threadpool_limits
from hog_hsv_svm.country_portrait_features import features
from hog_hsv_svm.features import _bbox_iou_many


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    selection=json.loads((ROOT/'reports/training/selected.json').read_text())
    assert selection['selected'] is not None,'No candidate passed validation and every development case'
    out=ROOT/selection['directory'];path=out/'classifier_candidate.joblib';bundle=joblib.load(path);model=bundle['pipeline']
    dataset=dataset_path()
    lock=dict(selected=selection['selected'],classifier_sha256=sha(path),localizer_sha256=sha(ROOT/'models/flag_localizer.joblib'),
        feature_sha256=bundle['country_preprocessing_sha256'],dataset_sha256=sha(dataset))
    lock_path=out/'selection_lock.json'
    if lock_path.exists():assert json.loads(lock_path.read_text())==lock,'Locked release changed; do not retune on test'
    else:lock_path.write_text(json.dumps(lock,indent=2))
    data=zipfile.ZipFile(dataset);records=list(csv.DictReader(io.StringIO(data.read('test/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};annotations={}
    for r in records:annotations.setdefault('test/'+r['filename'],[]).append(r)
    cache=ROOT/bundle['evaluation_cache_directory']
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def prepare(split,cases):
        target=cache/(split+'.npz')
        if target.exists():
            with np.load(target) as saved:return saved['features'],saved['target']
        x=[];y=[]
        for i,(name,box,label) in enumerate(cases):
            im=load(name);a,b,c,d=box;x.append(features(im[b:d,a:c],bundle['feature_config']));y.append(label)
            if (i+1)%40==0:print(split,i+1,flush=True)
        x=np.stack(x);y=np.array(y,dtype=str);np.savez(target,features=x,target=y);return x,y
    previous=json.loads((ROOT/'reports/reference/test_results.json').read_text())['rows']
    x,_=prepare('test_scene',[(r['file'],r['bbox'],'') for r in previous]);pred=model.predict(x);rows=[]
    for r,label in zip(previous,pred):
        recs=annotations[r['file']];boxes=[[int(float(a[k])) for k in ('xmin','ymin','xmax','ymax')] for a in recs]
        overlaps=_bbox_iou_many(r['bbox'],boxes)
        correct=bool(r['detected'] and any(canonical[a['class'].lower()]==label and overlaps[i]>=.5 for i,a in enumerate(recs)))
        rows.append(dict(r,country=str(label) if r['detected'] else None,end_to_end=correct,
            previous_country=r['country'],previous_correct=r['end_to_end'],expected_countries=[canonical[a['class'].lower()] for a in recs],gt_boxes=boxes))
    gt_cases=[('test/'+r['filename'],[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')],canonical[r['class'].lower()]) for r in records]
    gx,gy=prepare('test_crop',gt_cases);gp=model.predict(gx)
    report=dict(scene_images=len(rows),scene_correct=sum(r['end_to_end'] for r in rows),scene_accuracy=float(np.mean([r['end_to_end'] for r in rows])),
        crop_samples=len(gy),crop_correct=int(np.sum(gp==gy)),crop_accuracy=float(np.mean(gp==gy)),
        fixed=sum(r['end_to_end'] and not r['previous_correct'] for r in rows),regressed=sum(not r['end_to_end'] and r['previous_correct'] for r in rows),
        localizer_changed=False,benchmark_note='Previously evaluated test split; not used to fit or select the final classifier',rows=rows)
    (out/'test_results.json').write_text(json.dumps(report,indent=2));(out/'test_failures.json').write_text(json.dumps([r for r in rows if not r['end_to_end']],indent=2))
    print('LOCKED BENCHMARK',{k:v for k,v in report.items() if k!='rows'},flush=True)


if __name__=='__main__':main()
