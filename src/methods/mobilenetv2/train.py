from src.common.cnn_training import fit


def train(model, classes, loaders, config, device, path):
    return fit(model, "mobilenetv2", classes, loaders, config, device, path)
