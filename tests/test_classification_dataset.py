"""Check model inputs preserve geometry and use the recorded normalization."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch

from mfwd.classification.dataset import SpeciesDataset,rgb_letterbox


class ClassificationInputTests(unittest.TestCase):
    def test_non_square_crop_preserves_aspect_and_padding(self):
        image=Image.new('RGB',(10,20),(255,0,0))
        result=rgb_letterbox(image,8)
        self.assertEqual(result.shape,(8,8,3))
        self.assertTrue(np.all(result[:,:2]==0))
        self.assertTrue(np.all(result[:,6:]==0))
        self.assertTrue(np.all(result[:,2:6,0]==255))
        self.assertTrue(np.all(result[:,2:6,1:]==0))

    def test_rgb_and_class_label_without_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'crop.png'
            Image.new('RGB',(8,8),(255,0,0)).save(path)
            # No mask or true species input is required to produce a tensor.
            ds=SpeciesDataset([{'image_path':str(path),'class_id':'3'}],size=8)
            x,label,index=ds[0]
            expected=torch.tensor([(1-.485)/.229,-.456/.224,-.406/.225])
            self.assertEqual(x.shape,(3,8,8))
            self.assertTrue(torch.allclose(x[:,0,0],expected,atol=1e-6))
            self.assertEqual((label,index),(3,0))
            self.assertTrue(torch.equal(x,ds[0][0]))

    def test_bounded_cache_preserves_pixels_labels_and_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            rows=[]
            for i in range(3):
                path=Path(directory)/f'crop{i}.png'
                pixels=np.arange(7*11*3,dtype=np.uint8).reshape(7,11,3)+i
                Image.fromarray(pixels).save(path)
                rows.append({'image_path':str(path),'class_id':str(i)})
            full=SpeciesDataset(rows,size=16,augment=True)
            bounded=SpeciesDataset(rows,size=16,augment=True,cache_limit=1)
            uncached=SpeciesDataset(rows,size=16,augment=True,cache_limit=0)
            for index in (0,1,0,2,1):
                torch.manual_seed(67);a=full[index]
                torch.manual_seed(67);b=bounded[index]
                torch.manual_seed(67);c=uncached[index]
                self.assertTrue(torch.equal(a[0],b[0]))
                self.assertTrue(torch.equal(a[0],c[0]))
                self.assertEqual(a[1:],b[1:])
                self.assertEqual(a[1:],c[1:])
                self.assertLessEqual(len(bounded.cache),1)
                self.assertEqual(len(uncached.cache),0)


if __name__=='__main__':
    unittest.main()
