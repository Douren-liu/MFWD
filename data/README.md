# Local MFWD data

Place an existing MFWD dataset here, or set `MFWD_ROOT` to its location.
Dataset images and annotations are not distributed in this repository.
Obtain MFWD separately and follow its original usage and citation terms.

```text
MFWD/
└── data/
    ├── gt.csv
    ├── class_map.txt
    ├── jpegs/<species>/<tray>/.../*.jpeg
    └── masks/
        ├── semantic_segmentation/<same relative path>.png
        └── panoptic_segmentation/<same relative path>.png
```

The source adapter follows the original pipeline's `.jpeg` layout. It checks
file presence before preparation; preparation verifies decoded pixels,
annotation matching and image/mask dimensions and records rejected samples.
