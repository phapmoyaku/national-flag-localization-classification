from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from src.common.cnn import FlagLocalizer


def make_model(n_classes, pretrained, dropout):
    net = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
    return FlagLocalizer(net.features, net.last_channel, n_classes, dropout)
