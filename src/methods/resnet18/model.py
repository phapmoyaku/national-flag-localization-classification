from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from src.common.cnn import FlagLocalizer


def make_model(n_classes, pretrained, dropout):
    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    features = nn.Sequential(*list(net.children())[:-2])
    return FlagLocalizer(features, net.fc.in_features, n_classes, dropout)
