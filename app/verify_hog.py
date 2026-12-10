"""Reproduce metrics and exercise the real Gradio HTTP API without changing weights.

Run: python verify_hog.py
Reference flag checks are a smoke test, not an estimate of real-world accuracy.
"""
from __future__ import annotations

import contextlib
import importlib.metadata
import json
import socket
import statistics
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

import app


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parent
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("gradio", "numpy", "scikit-learn", "scikit-image", "torch", "torchvision")},
        "weights_modified": False,
        "limitations": [
            "Scene evaluation is recorded separately in the notebook reports.",
            "Cached features evaluate classification on annotated crops, not scene localization.",
            "The 11 reference flag illustrations are smoke tests, not an independent test set.",
            "Runtime versions and model loading warnings are recorded; cross-version compatibility is not assumed.",
        ],
    }
    clf_choice = app.find_hog_classifier_files()[0]
    loc_choice = app.find_hog_localizer_files()[0]
    report['active_models'] = {'classifier': clf_choice, 'localizer': loc_choice}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", UserWarning)
        pipeline, _, cfg, _ = app.load_hog_classifier(clf_choice)
        app.load_hog_localizer(loc_choice)
    report["model_loading_warnings"] = sorted(set(str(w.message) for w in recorded))
    for split in ("val", "test"):
        if cfg.get('country_preprocessing'):
            import joblib
            bundle = joblib.load(app._resolve_model_choice(clf_choice))
            cache = (root / bundle['evaluation_cache_directory']).resolve()
            assert cache.is_relative_to(root)
            feature_path = cache / f'{split}_crop.npz'
        else:
            feature_path = next((root / "hog_hsv_svm").glob(f"features_{split}*.npz"))
        with np.load(feature_path) as data:
            features = data["features"]
            labels = data["target"] if cfg.get('country_preprocessing') else data["labels"]
            predicted = pipeline.predict(features)
            scores = pipeline.decision_function(features)
            exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            softmax_top = (exp_scores / exp_scores.sum(axis=1, keepdims=True)).max(axis=1)
            correct = predicted == labels
            report[f"cached_{split}"] = {
                "samples": len(labels), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
                "correct_with_softmax_below_50_percent": int((correct & (softmax_top < .5)).sum()),
            }

    # Warm up so timing compares inference, not model loading.
    app._run_hog_inference(Image.open(root / "flag_images/Vietnam.webp").convert("RGB"),
                           {}, clf_choice, None, app.HOG_INPUT_CROPPED)
    checks = []
    for path in sorted((root / "flag_images").glob("*.webp")):
        with Image.open(path) as source:
            image = source.convert("RGB")
        row = {"image": path.name, "expected": path.stem}
        for key, mode in (("scene", app.HOG_INPUT_SCENE), ("cropped", app.HOG_INPUT_CROPPED)):
            start = time.perf_counter()
            result = app._run_hog_inference(image, {}, clf_choice, loc_choice, mode)
            row[key] = {
                "ok": result["ok"], "predicted": result.get("top_class"),
                "correct": result.get("top_class") == path.stem,
                "bbox": result.get("bbox_px"), "loc_score": result.get("loc_score"),
                "milliseconds": round((time.perf_counter() - start) * 1000, 2),
            }
            if not result["ok"]:
                row[key]["error"] = result["status"]
        checks.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report["reference_flag_checks"] = checks
    report["reference_summary"] = {
        key: {
            "correct": sum(row[key]["correct"] for row in checks), "total": len(checks),
            "median_milliseconds": statistics.median(row[key]["milliseconds"] for row in checks),
        } for key in ("scene", "cropped")
    }

    # Start an isolated local server; leave any user-running app untouched.
    from gradio_client import Client, handle_file
    with contextlib.closing(socket.socket()) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ui = app.build_ui()
    try:
        ui.launch(server_name="127.0.0.1", server_port=port, inbrowser=False,
                  prevent_thread_lock=True, quiet=True, css=app.CUSTOM_CSS)
        url = f"http://127.0.0.1:{port}"
        with urlopen(url + "/config", timeout=15) as response:
            config = json.load(response)
        assert config["enable_queue"] is True
        client = Client(url, verbose=False)
        result = client.predict(
            app.METHOD_HOG, handle_file(str(root / "flag_images/Thailand.webp")),
            app.find_resnet_weight_files()[0], clf_choice, loc_choice,
            app.HOG_INPUT_CROPPED, api_name="/run_selected_method",
        )
        assert "Thái Lan" in result[0] or "Thailand" in result[0], result[0]
        assert result[-1] is not None, "Crop image missing from HTTP result"
        scene_result = client.predict(
            app.METHOD_HOG, handle_file(str(root / "flag_images/Thailand.webp")),
            app.find_resnet_weight_files()[0], clf_choice, loc_choice,
            app.HOG_INPUT_SCENE, api_name="/run_selected_method",
        )
        assert scene_result[7] is not None, 'Scene result image is missing'
        assert scene_result[8], 'Scene explanation is missing'
        user_cases = []
        flag_info = app._load_flag_info()
        user_fixtures = [("thailand_waving_sky.png", "Thailand"), ("vietnam_backlit.png", "Vietnam")]
        if cfg.get('country_preprocessing'):
            user_fixtures.append(("myanmar_vertical_scene.png", "Myanmar"))
        for fixture, country in user_fixtures:
            user_result = client.predict(
                app.METHOD_HOG, handle_file(str(root / "tests/fixtures" / fixture)),
                app.find_resnet_weight_files()[0], clf_choice, loc_choice,
                app.HOG_INPUT_SCENE, api_name="/run_selected_method",
            )
            expected = app._get_display_name(country, flag_info)
            assert user_result[11]["label"] == expected, user_result[11]
            assert user_result[-1] is not None, "User regression crop missing"
            user_cases.append({"fixture": fixture, "expected": country, "result": "passed"})
        resnet_result = client.predict(
            app.METHOD_RESNET, handle_file(str(root / "flag_images/Thailand.webp")),
            app.find_resnet_weight_files()[0], clf_choice, loc_choice,
            app.HOG_INPUT_SCENE, api_name="/run_selected_method",
        )
        assert resnet_result[1] is not None, "ResNet result image is missing"
        assert resnet_result[5], "ResNet class scores are missing"
        cleared = client.predict(
            app.METHOD_HOG, None, app.find_resnet_weight_files()[0], clf_choice, loc_choice,
            app.HOG_INPUT_CROPPED, api_name="/run_selected_method",
        )
        assert cleared[-1] is None
        report["http_smoke"] = {
            "config": "passed", "cropped_thailand": "passed", "clear": "passed",
            "scene_inference": "passed", "switch_to_resnet": "passed",
            "user_regressions": user_cases,
        }
        print("HTTP cropped/scene Thailand, switch to ResNet and clear: passed", flush=True)
    finally:
        ui.close()
    path = root / "hog_validation_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cached_test": report["cached_test"],
                      "reference_summary": report["reference_summary"],
                      "http_smoke": report["http_smoke"]}, ensure_ascii=False, indent=2))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
