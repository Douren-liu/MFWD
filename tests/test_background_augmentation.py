import unittest
import torch
from mfwd.mask.background_augmentation import replace_background


class BackgroundTests(unittest.TestCase):
    def test_only_valid_background_changes(self):
        x=torch.arange(3*6*6).reshape(3,6,6).float()/108
        y=torch.zeros(1,6,6);y[:,2:4,2:4]=1
        valid=torch.zeros_like(y);valid[:,1:5,:]=1
        bg=torch.ones_like(x)*.9
        out=replace_background(x,y,valid,bg)
        region=(valid[0]>0)&(y[0]==0)
        self.assertTrue(torch.equal(out[:,~region],x[:,~region]))
        self.assertTrue(torch.equal(out[:,region],bg[:,region]))
        self.assertTrue(torch.equal(x,torch.arange(108).reshape(3,6,6).float()/108))


if __name__=='__main__':unittest.main()
