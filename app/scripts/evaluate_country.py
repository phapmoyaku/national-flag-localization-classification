"""Validate country preprocessing on development data; never select on test."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import cv2,joblib,numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from hog_hsv_svm import country_portrait_features as lighting
from hog_hsv_svm.country_lighting import LightingViewSVM
from hog_hsv_svm.localization import FlagLocalizer


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4);cv2.setNumThreads(4)
    base=joblib.load(ROOT/'training_assets/baseline_classifier.joblib');cfg=base['feature_config']
    digest=hashlib.sha256(Path(lighting.__file__).read_bytes()).hexdigest()[:12]
    out=ROOT/'reports/evaluation';out.mkdir(parents=True,exist_ok=True)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    def load(name):return cv2.imdecode(np.frombuffer(data.read(name),np.uint8),cv2.IMREAD_COLOR)
    def extract(name,cases):
        path=out/(name+'.npz')
        if path.exists():
            with np.load(path) as saved:
                return dict(features=saved['features'],cases=saved['cases'],
                    target=np.full(len(saved['features']),'') if name=='val_scene' else saved['target'])
        rows=[];labels=[];names=[]
        for i,(image,label,case) in enumerate(cases):
            rows.append(lighting.features(image,cfg));labels.append(label);names.append(case)
            if (i+1)%40==0:print(name,i+1,flush=True)
        result=dict(features=np.stack(rows),target=np.array(labels,dtype=str),cases=np.array(names));np.savez(path,**result);return result
    # Locked reference localizer boxes, never chosen using country classifier scores.
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    annotations={}
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    for r in records:annotations.setdefault('valid/'+r['filename'],[]).append(r)
    scene_cases=[];truth=[]
    for r in scenes:
        image=load(r['file']);x,y,z,t=r['bbox'];scene_cases.append((image[y:t,x:z],r['country'],r['file']))
        truth.append(annotations[r['file']][0]['class'])
    val=extract('val_scene',scene_cases)
    gt_cases=[]
    canonical={s.lower():s for s in base['classes']}
    for r in records:
        image=load('valid/'+r['filename']);x,y,z,t=[int(float(r[k])) for k in ('xmin','ymin','xmax','ymax')]
        gt_cases.append((image[y:t,x:z],canonical[r['class'].lower()],r['filename']))
    gt=extract('val_crop',gt_cases)
    regression=[]
    previous=json.loads((ROOT/'reports/reference/regression_weight_0.5.json').read_text())
    lookup={r['file']:r for r in previous}
    detector=FlagLocalizer(joblib.load(ROOT/'models/flag_localizer.joblib'))
    for filename,label,widths in [
        ('vietnam_backlit.png','Vietnam',(339,480,678,1024,1356)),
        ('thailand_waving_sky.png','Thailand',(281,411,563,750,1126)),
        ('myanmar_vertical_scene.png','Myanmar',(320,480,640,960,1280))]:
        original=Image.open(ROOT/'tests/fixtures'/filename).convert('RGB')
        for method in ('area','lanczos'):
            for width in widths:
                height=round(original.height*width/original.width)
                if method=='area':im=cv2.cvtColor(cv2.resize(np.array(original),(width,height),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                else:im=cv2.cvtColor(np.array(original.resize((width,height),Image.Resampling.LANCZOS)),cv2.COLOR_RGB2BGR)
                name=f'regression/{label}_{method}_{width}'
                box=lookup[name]['bbox'] if name in lookup else detector.detect(im)['bbox']
                x,y,z,t=box;regression.append((im[y:t,x:z],label,name))
    for path in sorted((ROOT/'flag_images').glob('*.webp')):
        regression.append((cv2.imread(str(path)),path.stem,path.stem+'_reference'))
    thai=cv2.imread(str(ROOT/'tests/fixtures/thailand_waving_sky.png'));regression.append((thai[228:513,170:512],'Thailand','thailand_cropped'))
    reg=extract('regression',regression);search=[]
    scene_target=np.array([canonical[s.lower()] for s in truth]);detected=np.array([r['detected'] for r in scenes]);iou=np.array([r['iou'] for r in scenes])
    for gain in (0.,.1,.2,.3):
        for limit in (0.,.25):
            model=LightingViewSVM(base['pipeline'],min_gain=gain,max_base_margin=limit)
            sp=model.predict(val['features']);gp=model.predict(gt['features']);rp=model.predict(reg['features'])
            row=dict(min_gain=gain,max_base_margin=limit,scene_accuracy=float(np.mean(detected&(iou>=.5)&(sp==scene_target))),
                crop_accuracy=float(np.mean(gp==gt['target'])),regression_correct=int(np.sum(rp==reg['target'])),regression_total=len(rp),
                regression_failures=reg['cases'][rp!=reg['target']].tolist())
            search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    report=dict(candidates=search,selected=selected,user_images_used_for_fitting=False,test_used_for_selection=False)
    (out/'selection.json').write_text(json.dumps(report,indent=2));(ROOT/'reports/evaluation/latest.json').write_text(json.dumps(dict(directory=str(out.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)


if __name__=='__main__':main()
