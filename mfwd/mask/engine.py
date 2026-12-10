"""Masked training loss and native-resolution, per-image plant metrics."""
from collections import defaultdict
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def segmentation_loss(logits, target, valid):
    logits = logits.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    p = logits.sigmoid() * valid
    y = target * valid
    dims = (1, 2, 3)
    dice = (2*(p*y).sum(dims)+1) / (p.sum(dims)+y.sum(dims)+1)
    return bce + 1 - dice.mean()


def overlap_metrics(prediction, target):
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    return {"tp": tp, "fp": fp, "fn": fn, "iou": tp/max(tp+fp+fn, 1), "dice": 2*tp/max(2*tp+fp+fn, 1)}


def aggregate(records):
    if not records:
        return {"images": 0, "tracks": 0, "image_macro_iou": None, "image_macro_dice": None, "track_macro_iou": None, "track_macro_dice": None}
    tracks = defaultdict(list)
    for r in records:
        tracks[(r["tray_id"], r["track_id"])].append(r)
    result = {"images": len(records), "tracks": len(tracks)}
    for metric in ("iou", "dice"):
        result["image_macro_"+metric] = float(np.mean([r[metric] for r in records]))
        result["track_macro_"+metric] = float(np.mean([np.mean([r[metric] for r in group]) for group in tracks.values()]))
    tp, fp, fn = (sum(r[k] for r in records) for k in ("tp", "fp", "fn"))
    result["pixel_micro_iou"] = tp/max(tp+fp+fn, 1)
    result["pixel_micro_dice"] = 2*tp/max(2*tp+fp+fn, 1)
    return result


@torch.inference_mode()
def evaluate(model, loader, device, prediction_dir=None, batch_pause=0.0):
    model.eval()
    records = []
    dataset = loader.dataset
    for x, target, valid, indices in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probabilities = model(x.to(device)).float().sigmoid().cpu()
        for j, index in enumerate(indices.tolist()):
            row = dataset.rows[index]
            left, top, nw, nh, w, h = dataset.cache[index][3]
            p = probabilities[j:j+1, :, top:top+nh, left:left+nw]
            native = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy() >= .5
            with Image.open(dataset.root / row["clean_mask"]) as im:
                truth = np.array(im) > 0
            result = {k: row[k] for k in ("sample_id", "tray_id", "track_id", "folder_species", "period", "size_group")}
            result.update(overlap_metrics(native, truth))
            records.append(result)
            if prediction_dir:
                Image.fromarray(native.astype(np.uint8)*255).save(prediction_dir / f"{row['sample_id']}.png")
        if batch_pause > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time.sleep(batch_pause)
    return aggregate(records), records
