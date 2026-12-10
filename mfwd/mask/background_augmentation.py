"""Training-only background replacement with stable per-sample/epoch randomness."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from mfwd.mask.baseline_dataset import PlantDataset


def replace_background(x, target, valid, background):
    output=x.clone()
    region=(valid[0]>0)&(target[0]==0)
    output[:,region]=background[:,region]
    return output


class BackgroundDataset(PlantDataset):
    def __init__(self, root, rows, size, bank, seed=67, probability=.5):
        super().__init__(root, rows, size, augment=True)
        if not 0<=probability<=1: raise ValueError('Invalid probability')
        self.seed,self.probability,self.epoch=seed,probability,0
        self.backgrounds=[]
        for record in json.loads((Path(bank)/'provenance.json').read_text(encoding='utf-8')):
            with Image.open(record['file']) as im:
                image=np.array(im.convert('RGB'))
            if image.shape != (size,size,3): raise ValueError('Background size mismatch')
            self.backgrounds.append(torch.from_numpy(image.transpose(2,0,1).copy()).float()/255)
        if not self.backgrounds: raise ValueError('Empty bank')

    def set_epoch(self, epoch): self.epoch=epoch

    def __getitem__(self,index):
        x,y,valid,index=super().__getitem__(index)
        token=f"{self.seed}:{self.epoch}:{self.rows[index]['sample_id']}".encode()
        digest=hashlib.sha256(token).digest()
        if int.from_bytes(digest[:8],'big')/2**64<self.probability:
            choice=int.from_bytes(digest[8:16],'big')%len(self.backgrounds)
            background=self.backgrounds[choice]
            # Match background texture resolution to upsampled small crops without changing plants.
            _,_,nw,nh,w,h=self.cache[index][3]
            if w<nw or h<nh:
                background=F.interpolate(background.unsqueeze(0),size=(min(h,nh),min(w,nw)),mode='bilinear',align_corners=False)
                background=F.interpolate(background,size=x.shape[-2:],mode='bilinear',align_corners=False)[0]
            x=replace_background(x,y,valid,background)
        return x,y,valid,index
