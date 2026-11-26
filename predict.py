"""Predict one image from the command line."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.common.bbox import draw_box
from src.common.dataset import read_image
from src.common.files import ROOT, WEIGHTS
from src.common.inference import load_predictor


def main():
    parser = argparse.ArgumentParser(description="Định vị và phân loại một lá cờ")
    parser.add_argument("--method", choices=WEIGHTS, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    image = read_image(args.image)
    result = load_predictor(args.method)(image)
    output = args.output or ROOT / "results" / "predictions" / args.method / (args.image.stem + ".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    draw_box(image, result.box).save(output)
    print(json.dumps({**asdict(result), "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
