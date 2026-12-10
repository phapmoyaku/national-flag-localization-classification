"""Select the trained lighting adapter on validation and development cases."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hog_hsv_svm.workflow import dataset_path, validate_inputs
import joblib,numpy as np
from threadpoolctl import threadpool_limits
from hog_hsv_svm.country_classifier import AdaptedLightingSVM
from hog_hsv_svm import country_portrait_features, country_lighting


def main():
    getattr(sys.stdout,'reconfigure',lambda **kw:None)(encoding='utf-8');threadpool_limits(4)
    base_path=ROOT/'training_assets/baseline_classifier.joblib';bundle=joblib.load(base_path)
    dataset = dataset_path()
    validate_inputs(hashlib.sha256(dataset.read_bytes()).hexdigest())
    data=zipfile.ZipFile(dataset)
    records=list(csv.DictReader(io.StringIO(data.read('valid/_annotations.csv').decode('utf-8-sig'))))
    canonical={s.lower():s for s in bundle['classes']};truth={'valid/'+r['filename']:canonical[r['class'].lower()] for r in records}
    scenes=json.loads((ROOT/'reports/reference/validation_results.json').read_text())['rows']
    source=ROOT/json.loads((ROOT/'reports/evaluation/latest.json').read_text())['directory']
    with np.load(source/'val_scene.npz') as saved:val_x=saved['features']
    with np.load(source/'val_crop.npz') as saved:crop_x=saved['features'];crop_y=saved['target']
    with np.load(source/'regression.npz') as saved:reg_x=saved['features'];reg_y=saved['target'];cases=saved['cases']
    labels=np.array([truth[r['file']] for r in scenes]);valid=np.array([r['detected'] and r['iou']>=.5 for r in scenes])
    train_dir=ROOT/json.loads((ROOT/'reports/training/latest.json').read_text())['directory']
    search=[];models={}
    for path in sorted(train_dir.glob('country_C*.joblib')):
        trained=joblib.load(path)
        for gain in (-.25,0.,.1,.2):
            for limit in (0.,.25):
                name=path.stem+f'_gain{gain}_limit{limit}'
                model=AdaptedLightingSVM(bundle['pipeline'],trained,min_gain=gain,max_base_margin=limit);models[name]=model
                pred=model.predict(val_x);crop=model.predict(crop_x);reg=model.predict(reg_x)
                row=dict(name=name,trained_model=path.name,min_gain=gain,max_base_margin=limit,
                    scene_accuracy=float(np.mean(valid&(pred==labels))),crop_accuracy=float(np.mean(crop==crop_y)),
                    regression_correct=int(np.sum(reg==reg_y)),regression_total=len(reg),regression_failures=cases[reg!=reg_y].tolist())
                search.append(row);print('VALIDATION',row,flush=True)
    eligible=[r for r in search if r['scene_accuracy']>=.725 and r['crop_accuracy']>=.91 and r['regression_correct']==r['regression_total']]
    selected=max(eligible,key=lambda r:(r['scene_accuracy'],r['crop_accuracy'],-r['max_base_margin'],r['min_gain'])) if eligible else None
    (train_dir/'selection.json').write_text(json.dumps(dict(candidates=search,selected=selected),indent=2))
    if selected is not None:
        cfg=dict(bundle['feature_config'],country_preprocessing=dict(recipe='portrait_canonical_gamma',gamma=.7,max_side=576,min_portrait_ratio=1.5))
        release=dict(bundle,pipeline=models[selected['name']],feature_config=cfg,schema='hog_hsv_svm_country',
            best_feature_recipe='enhanced_portrait_lighting',best_model_kind='linear_two_views',validation_accuracy=selected['crop_accuracy'],
            best_C=float(models[selected['name']].enhanced.named_steps['svm'].C),base_C=.1,
            validation_selection=selected,training_summary=json.loads((train_dir/'provenance.json').read_text()),
            evaluation_cache_directory=str(source.relative_to(ROOT)),
            source_country_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
            country_preprocessing_sha256=hashlib.sha256(Path(country_portrait_features.__file__).read_bytes()).hexdigest(),
            training_lighting_sha256=hashlib.sha256(Path(country_lighting.__file__).read_bytes()).hexdigest(),
            country_classifier_sha256=hashlib.sha256((ROOT/'hog_hsv_svm/country_classifier.py').read_bytes()).hexdigest())
        joblib.dump(release,train_dir/'classifier_candidate.joblib')
    (ROOT/'reports/training/selected.json').write_text(json.dumps(dict(directory=str(train_dir.relative_to(ROOT)),selected=selected),indent=2))
    print('SELECTED',selected,flush=True)


if __name__=='__main__':main()
