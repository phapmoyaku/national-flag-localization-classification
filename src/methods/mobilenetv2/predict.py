from src.common.cnn import load_cnn


def load_predictor(path, device="cpu"):
    return load_cnn(path, "mobilenetv2", device)
