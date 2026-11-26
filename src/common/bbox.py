from dataclasses import dataclass, field
from math import ceil, floor
from PIL import ImageDraw


@dataclass(frozen=True)
class Prediction:
    country: str
    box: tuple[int, int, int, int]
    score: float
    score_type: str
    class_scores: dict[str, float] = field(default_factory=dict)


def iou(a, b):
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return intersection / max(area(a) + area(b) - intersection, 1e-12)


def pixel_box(coords, size):
    w, h = size
    x0, y0, x1, y1 = coords
    left = max(0, min(w - 1, floor(x0 * w)))
    top = max(0, min(h - 1, floor(y0 * h)))
    return (left, top, max(left + 1, min(w, ceil(x1 * w))), max(top + 1, min(h, ceil(y1 * h))))


def draw_box(image, box, color="#ffad24"):
    marked = image.copy()
    x0, y0, x1, y1 = box
    ImageDraw.Draw(marked).rectangle((x0, y0, x1 - 1, y1 - 1), outline=color,
                                     width=max(1, round(min(image.size) / 160)))
    return marked
