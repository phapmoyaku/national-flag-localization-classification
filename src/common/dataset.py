"""Read the shared, one-flag-per-image annotation format."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Example:
    image_id: str
    path: Path
    label: int
    box: tuple[int, int, int, int]


def read_image(path):
    # Use stored pixel orientation, exactly as required for the annotation CSV.
    with Image.open(path) as image:
        return image.convert("RGB")


def load_data(data_dir):
    root = Path(data_dir)
    classes = json.loads((root / "classes.json").read_text(encoding="utf-8-sig"))
    if not isinstance(classes, list) or len(classes) < 2 or not all(
        isinstance(name, str) and name.strip() == name and name for name in classes
    ) or len(classes) != len(set(classes)):
        raise ValueError("classes.json cần danh sách ít nhất hai khóa quốc gia khác nhau.")
    labels = {name: i for i, name in enumerate(classes)}
    images = (root / "images").resolve()
    records = {}
    seen_paths = set()
    with (root / "annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(("image_id", "country", "xmin", "ymin", "xmax", "ymax")) <= set(reader.fieldnames or []):
            raise ValueError("annotations.csv thiếu cột. Xem docs/dataset/README.md.")
        for row in reader:
            key = row["image_id"]
            path = (images / key).resolve()
            if path in seen_paths or not path.is_relative_to(images) or not path.is_file():
                raise ValueError(f"{key}: đường dẫn ảnh thiếu, trùng hoặc ngoài data/images.")
            if row["country"] not in labels:
                raise ValueError(f"{key}: country chưa khai báo trong classes.json.")
            box = tuple(int(row[col]) for col in ("xmin", "ymin", "xmax", "ymax"))
            with Image.open(path) as image:
                w, h = image.size
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"{key}: bbox {box} không hợp lệ cho ảnh {w} × {h}.")
            records[key] = Example(key, path, labels[row["country"]], box)
            seen_paths.add(path)
    used = set()
    splits = {}
    for split in ("train", "val", "test"):
        lines = (root / "splits" / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        keys = [line.strip() for line in lines if line.strip()]
        if not keys or len(keys) != len(set(keys)) or used.intersection(keys) or set(keys) - records.keys():
            raise ValueError(f"{split}.txt rỗng, trùng ảnh hoặc chứa image_id chưa gán nhãn.")
        used.update(keys)
        splits[split] = [records[key] for key in keys]
    if used != records.keys():
        raise ValueError("Có ảnh đã gán nhãn nhưng chưa được chia tập.")
    if {row.label for row in splits["train"]} != set(range(len(classes))):
        raise ValueError("Tập train cần có ảnh cho mỗi quốc gia trong classes.json.")
    return classes, splits
