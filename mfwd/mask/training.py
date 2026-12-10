"""Train one all-period U-Net baseline; select using validation tracks only."""
from pathlib import Path
import argparse
from collections import defaultdict
import json
import os
import platform
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from mfwd.data.prepare import read_csv, write_csv, sha256_file
from mfwd.mask.baseline_dataset import PlantDataset
from mfwd.mask.unet import UNet
from mfwd.mask.engine import segmentation_loss, evaluate, aggregate


def select_training_rows(rows, period="All", sampling="natural", seed=67):
    """Select using train metadata only; match per-track counts across periods."""
    if period == "All":
        return list(rows)
    if sampling == "natural":
        return [r for r in rows if r["period"] == period]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["tray_id"], row["track_id"])].append(row)
    rng = random.Random(seed)
    selected = []
    for key, records in sorted(groups.items()):
        count = min(sum(r["period"] == p for r in records) for p in ("Early", "Middle", "Late"))
        candidates = sorted((r for r in records if r["period"] == period), key=lambda r: r["sample_id"])
        selected.extend(rng.sample(candidates, count))
    return selected


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def _run(args):
    if args.batch_pause < 0 or args.cpu_threads < 1:
        raise ValueError("batch_pause must be nonnegative and cpu_threads positive")
    root, out = Path(args.data).resolve(), Path(args.output).resolve()
    if args.resume:
        if not (out / "last.pt").exists():
            raise ValueError("Resume requires last.pt")
    else:
        out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing accidental full CPU training")
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    rows = read_csv(root / "manifest.csv")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    digest = sha256_file(root / "manifest.csv")
    if digest != summary["manifest_sha256"]:
        raise ValueError("Prepared manifest changed")
    split_rows = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    split_rows["train"] = select_training_rows(split_rows["train"], args.period, args.sampling, args.seed)
    if args.period != "All":
        split_rows["val"] = [r for r in split_rows["val"] if r["period"] == args.period]
    if not all(split_rows.values()):
        raise ValueError("Empty train, validation, or test selection")
    keys = {s: {(r["tray_id"], r["track_id"]) for r in records} for s, records in split_rows.items()}
    assert all(not (keys[s] & keys[t]) for s, t in (("train", "val"), ("train", "test"), ("val", "test")))
    if args.architecture == "unet":
        model = UNet(args.base).to(device)
        model_description = "4-pool U-Net, GroupNorm, bilinear decoder, base16 by default; no pretrained weights"
    else:
        from mfwd.mask.comparison import build_model
        model, model_description = build_model(args.architecture)
        model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    config = vars(args).copy()
    config.update(manifest_sha256=digest, python=platform.python_version(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                  parameters=sum(p.numel() for p in model.parameters()), loss="BCE(valid pixels) + per-image soft Dice", selection="native-resolution validation track-macro Dice", threshold=.5,
                  model=model_description, input="aspect-preserving letterbox, RGB /255; padding ignored", augmentation="independent horizontal and vertical flips", scope=summary["scope"], train_samples=len(split_rows["train"]), val_samples=len(split_rows["val"]), test_samples=len(split_rows["test"]))
    config["input"] = f"aspect-preserving letterbox, {args.color_mode} /255; padding ignored"
    config["grayscale_method"] = "PIL RGB->L->RGB before resize" if args.color_mode == "gray" else None
    if args.background_bank:
        if args.color_mode != "rgb":
            raise ValueError("Background control requires RGB")
        bank = Path(args.background_bank).resolve()
        provenance = json.loads((bank / "provenance.json").read_text(encoding="utf-8"))
        train_sources = {r["source_image"] for r in split_rows["train"]}
        heldout_sources = {r["source_image"] for s in ("val", "test") for r in split_rows[s]}
        if not all(r["source_image"] in train_sources and r["source_image"] not in heldout_sources for r in provenance):
            raise ValueError("Background source is not exclusive to the selected training set")
        config["background_hashes"] = {r["file"]: sha256_file(r["file"]) for r in provenance}
        config["background_provenance_sha256"] = sha256_file(bank / "provenance.json")
        config["augmentation"] += "; fixed-geometry training-only background replacement"
    if args.resume:
        old = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if old.get("color_mode", "rgb") != args.color_mode:
            raise ValueError("Resume configuration mismatch: color_mode")
        for k in ("background_bank", "background_probability", "background_hashes", "background_provenance_sha256"):
            if old.get(k, .5 if k == "background_probability" else None) != config.get(k):
                raise ValueError(f"Resume configuration mismatch: {k}")
        for k in ("manifest_sha256", "size", "base", "batch", "lr", "seed", "epochs", "patience", "architecture", "period", "sampling"):
            if old.get(k, {"architecture": "unet", "period": "All", "sampling": "natural"}.get(k)) != config[k]:
                raise ValueError(f"Resume configuration mismatch: {k}")
    else:
        save_json(out / "config.json", config)
        write_csv(out / "selected_samples.csv", [r for group in split_rows.values() for r in group])
    print("Caching train/validation inputs on CPU...", flush=True)
    datasets = {s: PlantDataset(root, split_rows[s], args.size, s == "train", color_mode=args.color_mode) for s in ("train", "val")}
    if args.background_bank:
        from mfwd.mask.background_augmentation import BackgroundDataset
        datasets["train"] = BackgroundDataset(root, split_rows["train"], args.size, args.background_bank, args.seed, args.background_probability)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {s: DataLoader(ds, batch_size=args.batch, shuffle=s == "train", num_workers=0, pin_memory=True, generator=generator if s == "train" else None) for s, ds in datasets.items()}
    history, best, stale, start_epoch = [], -1., 0, 1
    if args.resume:
        checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Optimizer.load_state_dict casts momentum tensors to parameter devices.
        scaler.load_state_dict(checkpoint["scaler"])
        history, best, stale, start_epoch = checkpoint["history"], checkpoint["best"], checkpoint["stale"], checkpoint["epoch"]+1
        torch.set_rng_state(checkpoint["rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        generator.set_state(checkpoint["loader_rng"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
    torch.cuda.reset_peak_memory_stats()
    # Record runtime limits separately, including when resuming an older run.
    with (out / "runtime_sessions.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "start_epoch": start_epoch, "batch_pause": args.batch_pause,
            "cpu_threads": args.cpu_threads, "epoch_seconds_include_pauses": True}) + "\n")
    wall_start = time.perf_counter()
    # A resumed smoke run advances one epoch, not the entire remaining schedule.
    final_epoch = min(args.epochs, start_epoch) if args.smoke else args.epochs
    for epoch in range(start_epoch, final_epoch+1):
        if stale >= args.patience:
            break
        epoch_start = time.perf_counter()
        if hasattr(datasets["train"], "set_epoch"):
            datasets["train"].set_epoch(epoch)
        model.train()
        running, count = 0., 0
        for batch_index, (x, y, valid, _) in enumerate(loaders["train"]):
            x, y, valid = (a.to(device, non_blocking=True) for a in (x, y, valid))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits = model(x)
                loss = segmentation_loss(logits, y, valid)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach()) * len(x)
            count += len(x)
            if args.batch_pause > 0:
                # Wait for queued GPU work before giving the GPU an idle interval.
                torch.cuda.synchronize(device)
                time.sleep(args.batch_pause)
            if (batch_index+1) % 50 == 0:
                print(f"Epoch {epoch} batch {batch_index+1}/{len(loaders['train'])} loss={running/count:.4f}", flush=True)
        val, _ = evaluate(model, loaders["val"], device, batch_pause=args.batch_pause)
        score = val["track_macro_dice"]
        if score > best + 1e-4:
            best, stale = score, 0
            save_checkpoint(out / "best.pt", {"model": model.state_dict(), "epoch": epoch, "val": val, "config": config})
        else:
            stale += 1
        entry = {"epoch": epoch, "train_loss": running/count, "val_track_dice": score, "val_track_iou": val["track_macro_iou"], "seconds": time.perf_counter()-epoch_start}
        history.append(entry)
        write_csv(out / "history.csv", history)
        save_checkpoint(out / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "history": history, "best": best, "stale": stale, "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(), "loader_rng": generator.get_state(), "python_rng": random.getstate(), "numpy_rng": np.random.get_state()})
        save_json(out / "status.json", {"status": "training", **entry, "best_val_dice": best, "peak_allocated_mb": torch.cuda.max_memory_allocated()/2**20})
        print(json.dumps(entry), flush=True)
    if args.smoke:
        save_json(out / "status.json", {"status": "smoke_complete", "epochs": len(history), "seconds": time.perf_counter()-wall_start, "test_evaluated": False, "peak_allocated_mb": torch.cuda.max_memory_allocated()/2**20})
        print("Smoke completed; test set was not loaded or evaluated.", flush=True)
        return
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    # Only now instantiate and evaluate the held-out test set.
    test_ds = PlantDataset(root, split_rows["test"], args.size, False, color_mode=args.color_mode)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    predictions = out / "test_predictions"
    predictions.mkdir(exist_ok=True)
    overall, records = evaluate(model, test_loader, device, predictions, batch_pause=args.batch_pause)
    write_csv(out / "test_per_image.csv", records)
    by_period = {p: aggregate([r for r in records if r["period"] == p]) for p in ("Early", "Middle", "Late")}
    by_size = {p: aggregate([r for r in records if r["size_group"] == p]) for p in ("Small", "Medium", "Large")}
    track_records = []
    groups = defaultdict(list)
    for r in records:
        groups[(r["tray_id"], r["track_id"], r["period"])].append(r)
    for (tray, track, period), group in sorted(groups.items()):
        track_records.append({"tray_id": tray, "track_id": track, "period": period, **aggregate(group)})
    write_csv(out / "test_per_track_period.csv", track_records)
    results = {"best_epoch": checkpoint["epoch"], "epochs_completed": len(history), "stopping": "validation_patience" if stale >= args.patience else "max_epochs", "best_validation": checkpoint["val"], "test": overall, "test_by_period": by_period, "test_by_size": by_size,
               "training_epoch_seconds_total": sum(r["seconds"] for r in history), "peak_allocated_mb": torch.cuda.max_memory_allocated()/2**20, "scope": summary["scope"], "test_evaluated_after_model_selection": True}
    save_json(out / "results.json", results)
    save_json(out / "status.json", {"status": "completed", **results})
    print(json.dumps(results, indent=2), flush=True)


