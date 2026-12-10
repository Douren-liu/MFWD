"""Freeze selected MFWD clean crops for exploratory species classification."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import argparse

import numpy as np
from PIL import Image

from mfwd.data.annotations import VARIETY_TO_SPECIES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output, config):
    source=Path(source).resolve()
    out=Path(output).resolve()
    from mfwd.data.source import MFWDSource
    dataset = config if isinstance(config, MFWDSource) else MFWDSource.from_config(config)
    classes=dataset.selected_species()
    if out == source or out.is_relative_to(source):
        raise ValueError('Classification output must be separate from source crops')
    with (source/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        original=list(csv.DictReader(f))
    rows=[]
    hashes={}
    for r in original:
        label=VARIETY_TO_SPECIES.get(r['label_id_raw'],r['label_id_raw'])
        if label not in classes or r['split'] not in ('train','val','test'):
            continue
        if label!=r['folder_species']:
            raise ValueError('Folder and per-plant label conflict')
        path=(source/r['clean_rgb']).resolve()
        mask_path=(source/r['clean_mask']).resolve()
        if not path.is_relative_to(source) or not mask_path.is_relative_to(source):
            raise ValueError('Crop escaped source directory')
        with Image.open(path) as im:
            im.load()
            w,h=im.size
            if im.mode!='RGB':raise ValueError('Expected RGB crop')
        with Image.open(mask_path) as im:
            mask=np.array(im)
            if im.size!=(w,h) or not set(np.unique(mask)).issubset({0,1}) or not np.any(mask):
                raise ValueError('Invalid target mask in existing clean crop')
        if r['period'] not in ('Early','Middle','Late'):
            raise ValueError('Invalid period')
        item={k:r[k] for k in ('sample_id','tray_id','track_id','split','period','capture_time',
                               'source_image','clean_box','target_pixels_in_crop')}
        item.update(species=label,raw_label=r['label_id_raw'],class_id=classes.index(label),
                    image_path=str(path),width=w,height=h,original_rgb_sha256=digest(path))
        rows.append(item)
        hashes[str(path)]=item['original_rgb_sha256']
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate samples')
    # A plant's repeated observations must never cross split boundaries.
    tracks={s:{(r['tray_id'],r['track_id']) for r in rows if r['split']==s} for s in ('train','val','test')}
    if any(tracks[s]&tracks[t] for s,t in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Track leakage')
    track_labels=defaultdict(set)
    pixel_duplicates=defaultdict(set)
    for r in rows:
        track_labels[(r['tray_id'],r['track_id'])].add(r['class_id'])
        with Image.open(r['image_path']) as im:
            arr=np.asarray(im)
        pixel_duplicates[(arr.shape,hashlib.sha256(arr.tobytes()).hexdigest())].add(r['split'])
    if any(len(v)!=1 for v in track_labels.values()):raise ValueError('Conflicting track labels')
    if any(len(v)>1 for v in pixel_duplicates.values()):raise ValueError('Exact crop duplicates across splits')
    summary={}
    for split in ('train','val','test'):
        group=[r for r in rows if r['split']==split]
        counts=dict(Counter(r['species'] for r in group))
        if set(counts)!=set(classes):raise ValueError('A split lacks a class')
        summary[split]=dict(images=len(group),tracks=len(tracks[split]),class_images=counts,
            class_tracks={c:len({(r['tray_id'],r['track_id']) for r in group if r['species']==c}) for c in classes},
            periods=dict(Counter(r['period'] for r in group)))
    cross_sources={}
    for s,t in [('train','val'),('train','test'),('val','test')]:
        a={r['source_image'] for r in rows if r['split']==s}
        b={r['source_image'] for r in rows if r['split']==t}
        cross_sources[s+'_'+t]=len(a&b)
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    # Hash exact LF-encoded bytes so frozen manifests are portable across OSes.
    content=buf.getvalue().encode('utf-8')
    protocol=dict(classes=classes,source_data=str(source),source_manifest_sha256=digest(source/'manifest.csv'),
        manifest_sha256=hashlib.sha256(content).hexdigest(),summary=summary,shared_source_images=cross_sources,
        data_scope='MFWD clean crops with inherited track split; same-tray exploratory evaluation.',
        input='224px aspect-preserving RGB letterbox with black padding; ImageNet mean/std; no mask used as input.',
        augmentation='Training-only independent horizontal and vertical flips.',
        model=f'ResNet18; ImageNet1K_V1 backbone; {len(classes)}-output classification head.',
        seed=67,batch_size=8,cpu_threads=2,batch_pause_seconds=0.2,
        head_epochs=5,finetune_max_epochs=20,finetune_patience=6,min_delta=0.0001,
        optimizer='AdamW: head lr=0.001; fine-tune lr=0.0001; weight_decay=0.0001; clip gradient norm=1; AMP.',
        fine_tune='All parameters trainable, BatchNorm running statistics fixed to ImageNet throughout.',
        class_weight='Train-only N/(number_of_classes*n_class) cross entropy.',
        selection='Maximum validation track-weighted macro-F1 across all epochs; ties within min_delta retain earlier checkpoint. Test only after final checkpoint selection.',
        evaluation='Image accuracy/macro-F1/confusion; equal-track accuracy and track-weighted macro-F1; All/Early/Middle/Late.',
        limitations=['Track-disjoint does not imply tray-disjoint evaluation.',
                     'Annotation-assisted crops are not automatic whole-tray detection.',
                     'Class coverage is required in train, validation and test.',
                     'Relative periods are not BBCH or biological age.'])
    protocol['source_config']=dict(dataset='MFWD', root=str(dataset.root), species=classes)
    out.mkdir(parents=True, exist_ok=True)
    for name,data in [('manifest.csv',content),('protocol.json',(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n').encode())]:
        path=out/name
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(f'Refusing to overwrite frozen local protocol: {path}')
        path.write_bytes(data)
    print(json.dumps(summary,indent=2),flush=True)
    print('Decoded all RGB/masks; track split, label consistency, exact crop duplicates checked.',flush=True)


    return out
