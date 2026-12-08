import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights, resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights, efficientnet_b0, EfficientNet_B0_Weights

def make_model(name='mobilenet_v3_small', pretrained=False, classes=43):
    weights=None
    if pretrained:
        weights={'mobilenet_v3_small':MobileNet_V3_Small_Weights.DEFAULT,'resnet18':ResNet18_Weights.DEFAULT,'mobilenet_v2':MobileNet_V2_Weights.DEFAULT,'efficientnet_b0':EfficientNet_B0_Weights.DEFAULT}.get(name)
    if name=='mobilenet_v3_small':
        m=mobilenet_v3_small(weights=weights); m.classifier[3]=nn.Linear(m.classifier[3].in_features,classes); return m
    if name=='resnet18':
        m=resnet18(weights=weights); m.fc=nn.Linear(m.fc.in_features,classes); return m
    if name=='mobilenet_v2':
        m=mobilenet_v2(weights=weights); m.classifier[1]=nn.Linear(m.classifier[1].in_features,classes); return m
    if name=='efficientnet_b0':
        m=efficientnet_b0(weights=weights); m.classifier[1]=nn.Linear(m.classifier[1].in_features,classes); return m
    class CNN(nn.Module):
        def __init__(self):
            super().__init__(); self.f=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.AdaptiveAvgPool2d(1)); self.fc=nn.Linear(128,classes)
        def forward(self,x): return self.fc(self.f(x).flatten(1))
    return CNN()
