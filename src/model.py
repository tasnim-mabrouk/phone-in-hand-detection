import torch.nn as nn
from torchvision import models


def build_model(arch, pretrained=True):
    w = "DEFAULT" if pretrained else None
    if arch == "resnet50":
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    else:
        raise ValueError(f"Architecture inconnue : {arch}")
    return m
