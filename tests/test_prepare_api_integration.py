"""Exercise the documented public preparation chain without CLI side effects."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from mfwd import data, mask, classification


class PrepareChainTests(unittest.TestCase):
    def test_two_species_prepare_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            rng = np.random.default_rng(67)
            for species, tray in [('ARTVU', '100'), ('POROL', '200')]:
                for day in (0, 1, 2, 10, 11, 12, 21, 22, 24):
                    stamp = (datetime(2021, 1, 1) + timedelta(days=day)).strftime('%YY%mM%dD_%HH%MM%SS')
                    stem = f'{species}_{tray}_{stamp}_img'
                    instance = np.zeros((16, 32), dtype=np.uint8)
                    for track in (1, 2, 3):
                        left = 2 + (track-1)*10
                        instance[2:6, left:left+4] = track
                        rows.append(dict(filename=f'{species}/{tray}/{stem}', tray_id=tray,
                                         track_id=str(track), label_id=species, bbox_id=f'{day}_{track}',
                                         xmin=left, ymin=2, xmax=left+4, ymax=6))
                    for folder, suffix, array in [
                        ('jpegs', '.jpeg', rng.integers(0, 256, (16, 32, 3), dtype=np.uint8)),
                        ('masks/semantic_segmentation', '.png', (instance > 0).astype(np.uint8)*255),
                        ('masks/panoptic_segmentation', '.png', instance),
                    ]:
                        path = root/'data'/folder/species/tray/(stem+suffix)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(array).save(path)
            with (root/'data/gt.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            source = data.MFWDSource(root, ('POROL', 'ARTVU'))
            bbox = data.prepare(source, root/'bbox')
            clean = mask.prepare(bbox, root/'clean')
            prepared = classification.prepare(clean, root/'classes', source)
            protocol = json.loads((prepared/'protocol.json').read_text(encoding='utf-8'))
            self.assertEqual(protocol['classes'], ['POROL', 'ARTVU'])
            for split in ('train', 'val', 'test'):
                self.assertEqual(protocol['summary'][split]['images'], 18)
                self.assertEqual(protocol['summary'][split]['tracks'], 2)
