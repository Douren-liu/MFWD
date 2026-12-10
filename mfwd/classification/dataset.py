"""Cached RGB crop input for species classification; no ground-truth mask input."""
import numpy as np
from collections import OrderedDict
from PIL import Image
import torch
from torch.utils.data import Dataset


def rgb_letterbox(image, size=224):
    image=image.convert('RGB')
    w,h=image.size
    scale=min(size/w,size/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    canvas=np.zeros((size,size,3),dtype=np.uint8)
    x,y=(size-nw)//2,(size-nh)//2
    canvas[y:y+nh,x:x+nw]=np.asarray(image.resize((nw,nh),Image.Resampling.BILINEAR))
    return canvas


class SpeciesDataset(Dataset):
    def __init__(self,rows,size=224,augment=False,cache_limit=None):
        self.rows,self.augment=rows,augment
        self.size,self.cache_limit=size,cache_limit
        if cache_limit is not None and cache_limit < 0:
            raise ValueError('cache_limit must be nonnegative or None')
        self.mean=torch.tensor([.485,.456,.406])[:,None,None]
        self.std=torch.tensor([.229,.224,.225])[:,None,None]
        self.cache=[] if cache_limit is None else OrderedDict()
        if cache_limit is None:
            for row in rows:
                with Image.open(row['image_path']) as im:
                    self.cache.append(rgb_letterbox(im,size))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        if self.cache_limit is None:
            rgb=self.cache[index]
        elif index in self.cache:
            rgb=self.cache[index]
            self.cache.move_to_end(index)
        else:
            with Image.open(self.rows[index]['image_path']) as im:
                rgb=rgb_letterbox(im,self.size)
            if self.cache_limit:
                self.cache[index]=rgb
                if len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        if self.augment:
            if torch.rand(())<.5:rgb=np.flip(rgb,axis=1)
            if torch.rand(())<.5:rgb=np.flip(rgb,axis=0)
        x=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().div_(255)
        return (x-self.mean)/self.std,int(self.rows[index]['class_id']),index
