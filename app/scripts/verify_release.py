"""Check final model predictions against the pre-reorganization baseline."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    target = ROOT / 'tests/fixtures/expected_predictions.json'
    classifier = app.find_hog_classifier_files()[0]
    localizer = app.find_hog_localizer_files()[0]
    paths = sorted((ROOT / 'flag_images').glob('*.webp')) + sorted((ROOT / 'tests/fixtures').glob('*.png'))
    rows = []
    for path in paths:
        image = Image.open(path).convert('RGB')
        result = app._run_hog_inference(image, {}, classifier, localizer, app.HOG_INPUT_SCENE)
        assert result['ok'], result.get('status')
        rows.append(dict(file=path.relative_to(ROOT).as_posix(), detected=result['detected'],
                         country=result.get('top_class'), bbox=list(result['bbox_px']) if result.get('bbox_px') else None))
        print(path.name, result.get('top_class'), flush=True)
    if args.record:
        target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Recorded', len(rows), 'baseline cases.', flush=True)
    else:
        assert rows == json.loads(target.read_text(encoding='utf-8')), 'Model behavior changed during reorganization'
        print('PASS:', len(rows), 'predictions and bounding boxes match exactly.', flush=True)


if __name__ == '__main__':
    main()
