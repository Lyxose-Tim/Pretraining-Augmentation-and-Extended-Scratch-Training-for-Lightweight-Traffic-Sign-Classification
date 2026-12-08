"""Torchvision backbones and preregistered MobileNetV3 adaptation modules."""
import torch
from torch import nn
from torchvision import models
ARCHS=('mobilenet_v3_small','resnet18','mobilenet_v2','efficientnet_b0','shufflenet_v2_x1_0')
WEIGHTS={'mobilenet_v3_small':models.MobileNet_V3_Small_Weights,'resnet18':models.ResNet18_Weights,
         'mobilenet_v2':models.MobileNet_V2_Weights,'efficientnet_b0':models.EfficientNet_B0_Weights,
         'shufflenet_v2_x1_0':models.ShuffleNet_V2_X1_0_Weights}

class MNV3MSF(nn.Module):
    TAPS=(3,8)
    def __init__(self,base):
        super().__init__();self.features=base.features
        old=base.classifier[0];new=nn.Linear(648,old.out_features)
        with torch.no_grad():
            new.weight.zero_();new.weight[:,:576].copy_(old.weight);new.bias.copy_(old.bias)
        self.classifier=nn.Sequential(new,*list(base.classifier.children())[1:])
    def forward(self,x):
        taps=[]
        for index,layer in enumerate(self.features):
            x=layer(x)
            if index in self.TAPS:taps.append(x.mean((2,3)))
        if (x.shape[1],taps[0].shape[1],taps[1].shape[1])!=(576,24,48):
            raise RuntimeError('Preregistered MSF tap channels do not match actual backbone.')
        return self.classifier(torch.cat([x.mean((2,3))]+taps,dim=1))

def build_model(arch,pretrained,num_classes,bn_momentum=None,ls_stem=False,msf_head=False):
    if arch not in ARCHS:raise ValueError('Unsupported architecture: '+arch)
    if (ls_stem or msf_head) and arch!='mobilenet_v3_small':raise ValueError('Adaptation requires MobileNetV3-Small.')
    weights=WEIGHTS[arch].DEFAULT if pretrained else None
    model=getattr(models,arch)(weights=weights)
    if arch in ('resnet18','shufflenet_v2_x1_0'):model.fc=nn.Linear(model.fc.in_features,num_classes)
    else:
        index=3 if arch=='mobilenet_v3_small' else 1
        model.classifier[index]=nn.Linear(model.classifier[index].in_features,num_classes)
    if ls_stem:model.features[0][0].stride=(1,1)
    if msf_head:model=MNV3MSF(model)
    if bn_momentum is not None:
        for layer in model.modules():
            if isinstance(layer,nn.BatchNorm2d):layer.momentum=bn_momentum
    model._v2_weights=str(weights) if weights else 'none'
    return model

def from_config(cfg,pretrained=None):
    return build_model(cfg['arch'],cfg['pretrained'] if pretrained is None else pretrained,cfg['num_classes'],
                       cfg['bn_momentum'],cfg['ls_stem'],cfg['msf_head'])
