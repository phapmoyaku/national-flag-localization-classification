"""Run from the repository root with python -m src.evaluate."""
import argparse
from pathlib import Path

from src.common.bbox import draw_box
from src.common.dataset import load_data, read_image
from src.common.files import ROOT, WEIGHTS, write_csv
from src.common.inference import load_predictor
from src.common.metrics import evaluate


def run(data_dir, checkpoint_dir, output):
    classes, splits = load_data(data_dir)
    summaries = []
    by_id = {row.image_id: row for row in splits["test"]}
    for method in WEIGHTS:
        predict = load_predictor(method, checkpoint_dir)
        metrics, details = evaluate(predict, splits["test"], classes)
        summaries.append(dict(method=method, **metrics))
        write_csv(output / method / "test_predictions.csv", details)
        # One representative per outcome when that outcome exists.
        seen = set()
        for item in details:
            good = item["actual"] == item["predicted"] and item["iou"] >= 0.5
            outcome = "correct" if good else "error"
            if outcome in seen:
                continue
            seen.add(outcome)
            image = draw_box(read_image(by_id[item["image_id"]].path), item["true_box"], "#00b77f")
            image = draw_box(image, item["predicted_box"])
            dest = output / "examples" / method
            dest.mkdir(parents=True, exist_ok=True)
            image.save(dest / f"{outcome}.png")
        for missing in {"correct", "error"} - seen:
            (output / "examples" / method / f"{missing}.png").unlink(missing_ok=True)
        print(method, metrics, flush=True)
    write_csv(output / "comparison.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="So sánh cả ba checkpoint trên cùng tập test")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.data, args.checkpoints, args.output)
