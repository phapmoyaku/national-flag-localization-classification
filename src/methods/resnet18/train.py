from src.common.cnn_training import fit


def train(model, classes, loaders, config, device, path):
    return fit(model, "resnet18", classes, loaders, config, device, path)
