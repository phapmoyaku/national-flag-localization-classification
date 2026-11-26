import torch
from torch import nn
from torch.utils.data import DataLoader

from .bbox import iou, pixel_box
from .cnn import FlagDataset
from .files import atomic_target
from .metrics import Metrics, rank


def make_loaders(splits, config):
    rng = torch.Generator().manual_seed(config["seed"])
    return {name: DataLoader(FlagDataset(splits[name], config, name == "train"),
                             batch_size=config["batch_size"], shuffle=name == "train",
                             num_workers=0, generator=rng if name == "train" else None)
            for name in ("train", "val")}


def run_epoch(model, loader, device, weight, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if frozen:
        model.backbone.eval()  # also freeze running BatchNorm statistics
    totals = Metrics()
    loss_sum = 0.
    with torch.set_grad_enabled(training):
        for images, labels, targets, sizes in loader:
            images, labels, targets = images.to(device), labels.to(device), targets.to(device)
            logits, boxes = model(images)
            cls_loss = nn.functional.cross_entropy(logits, labels)
            box_loss = nn.functional.smooth_l1_loss(boxes, targets, beta=0.1)
            loss = cls_loss + weight * box_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(images)
            matches = (logits.argmax(1) == labels).tolist()
            for match, pred, gt, size in zip(matches, boxes.detach().tolist(), targets.tolist(), sizes.tolist()):
                w, h = size
                truth = tuple(round(v * d) for v, d in zip(gt, (w, h, w, h)))
                totals.add(match, iou(pixel_box(pred, size), truth))
    return loss_sum / totals.count, totals.summary()


def fit(model, method, classes, loaders, config, device, path):
    if not 0 <= config["warmup_epochs"] < config["epochs"]:
        raise ValueError("Cần 0 ≤ warmup_epochs < epochs.")
    model.to(device)
    backbone = list(model.backbone.parameters())
    heads = list(model.classifier.parameters()) + list(model.regressor.parameters())
    optimizer = torch.optim.AdamW([{"params": heads, "lr": config["lr_heads"]},
                                   {"params": backbone, "lr": config["lr_backbone"]}],
                                  weight_decay=config["weight_decay"])
    history, best = [], None
    for epoch in range(1, config["epochs"] + 1):
        frozen = epoch <= config["warmup_epochs"]
        model.backbone.requires_grad_(not frozen)
        train_loss, _ = run_epoch(model, loaders["train"], device, config["box_weight"], optimizer, frozen)
        val_loss, metrics = run_epoch(model, loaders["val"], device, config["box_weight"])
        report = dict(epoch=epoch, stage="heads" if frozen else "fine_tune",
                      train_loss=train_loss, val_loss=val_loss, **metrics)
        print(report, flush=True)
        history.append(report)
        if best is None or rank(metrics) > best:
            best = rank(metrics)
            with atomic_target(path) as temporary:
                torch.save(dict(method=method, classes=classes, config=config, epoch=epoch,
                                val_metrics=metrics, state_dict=model.state_dict()), temporary)
    return history
