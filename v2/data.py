"""Preregistered v2 image transforms and deterministic training loaders."""
import csv
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from torchvision import transforms

def image_transform(cfg,train=False):
    size=cfg['input_size']
    ops=[transforms.Resize((size,size),interpolation=transforms.InterpolationMode.BILINEAR)]
    if train and cfg.get('geometric'):
        degrees=cfg['rotation_degrees'] if cfg['rotation_enabled'] else 0
        translate=(cfg['translate_fraction'],)*2 if cfg['translate_enabled'] else None
        ops.append(transforms.RandomApply([transforms.RandomAffine(degrees,translate=translate,fill=(128,128,128))],p=cfg['aug_p']))
    if train and cfg.get('photometric'):
        brightness=tuple(cfg['brightness_range']) if cfg['brightness_enabled'] else 1.0
        contrast=tuple(cfg['contrast_range']) if cfg['contrast_enabled'] else 1.0
        ops.append(transforms.RandomApply([transforms.ColorJitter(brightness=brightness,contrast=contrast)],p=cfg['aug_p']))
    ops.extend([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return transforms.Compose(ops)

class ImageDataset(Dataset):
    def __init__(self,manifest,cfg,train=False,seed=None):
        with open(manifest,newline='') as stream:self.rows=list(csv.DictReader(stream))
        self.transform=image_transform(cfg,train)
        self.labels=np.array([int(r['label']) for r in self.rows],dtype=np.int64)
        if train and cfg.get('label_shuffle'):
            if seed is None:raise ValueError('Label shuffle requires a registered seed.')
            self.labels=np.random.default_rng(seed).permutation(self.labels)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(row['path']) as image:x=self.transform(image.convert('RGB'))
        return x,int(self.labels[index]),row['sample_id']

def worker_init(worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed);np.random.seed(seed)

def loaders(cfg,seed,generator):
    train=ImageDataset(cfg['train_manifest'],cfg,True,seed)
    kwargs=dict(batch_size=cfg['batch_size'],num_workers=cfg['num_workers'],pin_memory=True,
                drop_last=False,persistent_workers=False,worker_init_fn=worker_init)
    sampler=None
    if cfg['class_balanced_sampling']:
        counts=np.bincount(train.labels,minlength=cfg['num_classes'])
        weights=np.array([float(counts[c])**(-cfg['cbs_power']) for c in train.labels])
        sampler=WeightedRandomSampler(weights,len(train),replacement=True,generator=generator)
    train_loader=DataLoader(train,shuffle=sampler is None,sampler=sampler,generator=generator,**kwargs)
    val_loader=DataLoader(ImageDataset(cfg['val_manifest'],cfg),shuffle=False,**kwargs) if cfg['val_manifest'] else None
    return train_loader,val_loader
