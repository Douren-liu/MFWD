from pathlib import Path
import os
MFWD_ROOT = Path(os.environ.get("MFWD_ROOT", "data/MFWD"))
IMAGE_ROOT = MFWD_ROOT / "data" / "jpegs"

SEMANTIC_MASK_ROOT = (
    MFWD_ROOT
    / "data"
    / "masks"
    / "semantic_segmentation"
)

PANOPTIC_MASK_ROOT = (
    MFWD_ROOT
    / "data"
    / "masks"
    / "panoptic_segmentation"
)

GT_PATH = MFWD_ROOT / "data" / "gt.csv"

CLASS_MAP_PATH = MFWD_ROOT / "data" / "class_map.txt"

#size
IMAGE_SIZE = 512
BATCH_SIZE = 4

RANDOM_SEED = 67

# Dataset split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15