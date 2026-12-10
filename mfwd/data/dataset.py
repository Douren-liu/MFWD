from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class MFWDDataset(Dataset):
    def __init__(
        self,
        image_dir: Path, #data sourse
        mask_dir: Path,
        transform=None, #argument type
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.samples = self._build_pairs()

    def _build_pairs(self):
        samples = []

        image_files = sorted(self.image_dir.glob("*.jpeg"))

        for image_path in image_files:
            mask_path = self.mask_dir / f"{image_path.stem}.png"

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Mask not found for: {image_path.name}"
                )

            samples.append((image_path, mask_path))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        mask = np.array(mask)
        mask = (mask>0).astype(np.uint8) #transform 0=background，1=weed

        if self.transform is not None:
            image, mask = self.transform(image, mask)


        return image, mask