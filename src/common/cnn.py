"""Shared full-image localizer, transforms and checkpoint inference."""
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms as T

from .bbox import Prediction, pixel_box
from .dataset import read_image


class FlagDataset(Dataset):
    def __init__(self, rows, config, training):
        self.rows = rows
        self.transform = image_transform(config, training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(row.path)
        w, h = image.size
        box = torch.tensor(row.box, dtype=torch.float32) / torch.tensor([w, h, w, h])
        return self.transform(image), row.label, box, torch.tensor([w, h])


def image_transform(config, training=False):
    size = config["image_size"]
    ops = [T.Resize((size, size), antialias=True)]
    if training:
        ops.append(T.ColorJitter(brightness=config["jitter"], contrast=config["jitter"]))
    return T.Compose(ops + [T.ToTensor(), T.Normalize(config["mean"], config["std"])])


class FlagLocalizer(nn.Module):
    def __init__(self, backbone, channels, n_classes, dropout):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(channels, n_classes))
        self.regressor = nn.Sequential(nn.Conv2d(channels, 64, 1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3)),
                                       nn.Flatten(), nn.Linear(64 * 3 * 3, 128), nn.ReLU(), nn.Linear(128, 4))

    def forward(self, images):
        features = self.backbone(images)
        offsets, sizes = self.regressor(features).sigmoid().chunk(2, dim=1)
        # Place each box inside the image while keeping its width and height positive.
        top_left = offsets * (1 - sizes)
        return self.classifier(features), torch.cat((top_left, top_left + sizes), dim=1)


def build_model(method, n_classes, pretrained, dropout):
    if method == "mobilenetv2":
        from src.methods.mobilenetv2.model import make_model
    elif method == "resnet18":
        from src.methods.resnet18.model import make_model
    else:
        raise ValueError(f"Unknown CNN: {method}")
    return make_model(n_classes, pretrained, dropout)


def load_cnn(path, method, device="cpu"):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["method"] != method:
        raise ValueError(f"Checkpoint không thuộc {method}.")
    config, classes = bundle["config"], bundle["classes"]
    model = build_model(method, len(classes), False, config["dropout"])
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    transform = image_transform(config)

    @torch.inference_mode()
    def predict(image):
        logits, boxes = model(transform(image).unsqueeze(0).to(device))
        probabilities = logits[0].softmax(0)
        score, label = probabilities.max(0)
        return Prediction(classes[label.item()], pixel_box(boxes[0].tolist(), image.size),
                          score.item(), "softmax", dict(zip(classes, probabilities.tolist())))
    return predict
