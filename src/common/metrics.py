from dataclasses import dataclass
from .bbox import iou
from .dataset import read_image


@dataclass
class Metrics:
    count: int = 0
    correct: int = 0
    overlap: float = 0.0
    joint: int = 0

    def add(self, correct, overlap):
        self.count += 1
        self.correct += int(correct)
        self.overlap += overlap
        self.joint += int(correct and overlap >= 0.5)

    def summary(self):
        return dict(classification_accuracy=self.correct / self.count,
                    mean_iou=self.overlap / self.count,
                    correct_class_and_iou_at_least_0_5=self.joint / self.count)


def evaluate(predict, rows, classes):
    totals = Metrics()
    details = []
    for row in rows:
        image = read_image(row.path)
        result = predict(image)
        truth = classes[row.label]
        overlap = iou(row.box, result.box)
        totals.add(result.country == truth, overlap)
        details.append(dict(image_id=row.image_id, actual=truth, predicted=result.country,
                            true_box=row.box, predicted_box=result.box, iou=overlap))
    return totals.summary(), details


def rank(metrics):
    return (metrics["correct_class_and_iou_at_least_0_5"], metrics["mean_iou"],
            metrics["classification_accuracy"])
