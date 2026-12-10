"""Configurable MFWD ResNet18 baseline, validation-only model selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from mfwd.classification.dataset import SpeciesDataset
from mfwd.classification.metrics import classification_metrics,summarize_by_period


def json_save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def checkpoint_save(path,value):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp);temp.replace(path)


def pause(device,seconds):
    if seconds:
        torch.cuda.synchronize(device);time.sleep(seconds)


@torch.inference_mode()
def evaluate(model,loader,device,seconds,num_classes,progress=None):
    model.eval();records=[]
    for batch_index,(x,y,indices) in enumerate(loader,1):
        with torch.autocast(device_type='cuda'):
            probs=model(x.to(device,non_blocking=True)).float().softmax(1).cpu()
        predictions=probs.argmax(1)
        for j,index in enumerate(indices.tolist()):
            row=loader.dataset.rows[index]
            result={k:row[k] for k in ('sample_id','tray_id','track_id','period','species','capture_time')}
            result.update(true_class=int(y[j]),pred_class=int(predictions[j]),probabilities=probs[j].tolist(),
                          probability=float(probs[j,predictions[j]]))
            records.append(result)
        pause(device,seconds)
        if progress and (batch_index%100==0 or batch_index==len(loader)):
            progress(batch_index,len(loader))
    return classification_metrics(records,num_classes),records


def freeze_bn(model):
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()


def _run(args):
    root=args.data.resolve();protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for key in ('seed', 'batch_size', 'cpu_threads', 'batch_pause_seconds',
                'head_epochs', 'finetune_max_epochs', 'finetune_patience'):
        value = getattr(args, key, None)
        if value is not None:
            protocol[key] = value
    validation_only=getattr(args,'validation_only',False) or protocol.get('validation_only',False)
    manifest=root/'manifest.csv'
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest!=protocol['manifest_sha256']:raise RuntimeError('Frozen manifest hash changed')
    out=Path(getattr(args, 'output', None) or root/('smoke' if args.smoke else 'resnet18_All'))
    out.mkdir(parents=True, exist_ok=False)
    config=dict(protocol,smoke=args.smoke,torch=torch.__version__,validation_only=validation_only)
    config['cache_limit_per_split']=getattr(args,'cache_limit',None)
    json_save(out/'status.json',dict(status='preparing',test_evaluated=False))
    torch.set_num_threads(protocol['cpu_threads'])
    random.seed(protocol['seed']);np.random.seed(protocol['seed']);torch.manual_seed(protocol['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refuse accidental CPU full training')
    device=torch.device('cuda');torch.cuda.manual_seed_all(protocol['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    config['gpu']=torch.cuda.get_device_name(0)
    weights=root/'weights/resnet18-f37072fd.pth'
    weight_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
    if not weight_hash.startswith('f37072fd'):raise RuntimeError('Pretrained hash mismatch')
    config['weight_sha256']=weight_hash
    with manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    # Verify input bytes before training. Never load test images in a smoke run.
    for row in rows:
        if (args.smoke or validation_only) and row['split']=='test':continue
        if hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()!=row['original_rgb_sha256']:
            raise RuntimeError('Source crop changed: '+row['sample_id'])
    split_rows={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    if args.smoke:
        for split in ('train','val'):
            representatives={}
            for row in split_rows[split]:representatives.setdefault((row['class_id'],row['period']),row)
            split_rows[split]=list(representatives.values())
    train=SpeciesDataset(split_rows['train'],augment=True,cache_limit=config['cache_limit_per_split'])
    val=SpeciesDataset(split_rows['val'],cache_limit=config['cache_limit_per_split'])
    generator=torch.Generator().manual_seed(protocol['seed'])
    loaders={s:DataLoader(ds,batch_size=protocol['batch_size'],shuffle=s=='train',num_workers=0,
                         pin_memory=True,generator=generator if s=='train' else None)
             for s,ds in [('train',train),('val',val)]}
    model=resnet18(weights=None)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    # The saved class order defines logit IDs for both training and prediction.
    model.fc=nn.Linear(model.fc.in_features,len(protocol['classes']))
    model=model.to(device)
    for p in model.parameters():p.requires_grad=False
    for p in model.fc.parameters():p.requires_grad=True
    counts=np.bincount([int(r['class_id']) for r in rows if r['split']=='train'],minlength=len(protocol['classes']))
    class_weights=torch.tensor(counts.sum()/(len(counts)*counts),dtype=torch.float32,device=device)
    config['class_weights']=class_weights.cpu().tolist()
    config['parameters']=sum(p.numel() for p in model.parameters())
    config['selected_classes']=protocol['classes']
    if not args.smoke:
        snapshot=out/'code_snapshot'
        package=Path(__file__).resolve().parents[1]
        for path in list(package.rglob('*.py')):
            target=snapshot/'mfwd'/path.relative_to(package)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
        config['code_sha256']={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*.py')}
    json_save(out/'config.json',config)
    criterion=nn.CrossEntropyLoss(weight=class_weights)
    optimizer=torch.optim.AdamW(model.fc.parameters(),lr=.001,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda')
    history=[];best=-1.;stale=0;start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    total=1 if args.smoke else protocol['head_epochs']+protocol['finetune_max_epochs']
    for epoch in range(1,total+1):
        # Warm up the new head before fine-tuning the pretrained backbone.
        if epoch==protocol['head_epochs']+1:
            for p in model.parameters():p.requires_grad=True
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
            stale=0
        head=epoch<=protocol['head_epochs']
        if head:model.eval()
        else:model.train();freeze_bn(model)
        epoch_start=time.perf_counter();loss_sum=0.;count=0
        def progress(stage,batch,total_batches):
            json_save(out/'status.json',dict(status='training',stage=stage,epoch=epoch,
                batch=batch,batches=total_batches,epochs_max=total,elapsed_seconds=time.perf_counter()-start,
                test_evaluated=False))
            print(f'Progress epoch={epoch} {stage} batch={batch}/{total_batches}',flush=True)
        progress('train',0,len(loaders['train']))
        for batch_index,(x,y,_) in enumerate(loaders['train'],1):
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                loss=criterion(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            scaler.step(optimizer);scaler.update()
            loss_sum+=float(loss.detach())*len(y);count+=len(y)
            pause(device,protocol['batch_pause_seconds'])
            if batch_index%100==0 or batch_index==len(loaders['train']):
                progress('train',batch_index,len(loaders['train']))
        metrics,_=evaluate(model,loaders['val'],device,protocol['batch_pause_seconds'],len(counts),
                           progress=lambda batch,n:progress('val',batch,n))
        score=metrics['track_weighted_macro_f1']
        improved=score>best+protocol['min_delta']
        if improved:best=score;stale=0
        else:stale+=1
        record=dict(epoch=epoch,phase='head' if head else 'finetune',train_loss=loss_sum/count,
                    val_macro_f1=metrics['macro_f1'],val_track_weighted_macro_f1=score,
                    val_track_balanced_accuracy=metrics['track_balanced_accuracy'],
                    seconds=time.perf_counter()-epoch_start,best=improved)
        history.append(record)
        checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                        epoch=epoch,best_score=best,history=history,config=config)
        checkpoint_save(out/'last.pt',checkpoint)
        if improved:checkpoint_save(out/'best.pt',checkpoint)
        json_save(out/'history.json',history)
        json_save(out/'status.json',dict(status='smoke' if args.smoke else 'training',epoch=epoch,elapsed_seconds=time.perf_counter()-start))
        print(f"Epoch {epoch}/{total} {record['phase']}: loss={record['train_loss']:.4f}, val track-F1={score:.4f}, {record['seconds']:.1f}s",flush=True)
        if not head and stale>=protocol['finetune_patience']:break
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'])
    if args.smoke:
        json_save(out/'status.json',dict(status='smoke_passed',test_evaluated=False,seconds=time.perf_counter()-start))
        print('SMOKE PASSED: finite loss, gradient update, class logits, validation, checkpoint; no test evaluation.',flush=True)
        return
    val_metrics,val_records=evaluate(model,loaders['val'],device,protocol['batch_pause_seconds'],len(counts))
    if validation_only:
        json_save(out/'val_predictions.json',val_records)
        results=dict(classes=protocol['classes'],best_epoch=checkpoint['epoch'],epochs_completed=len(history),
                     elapsed_seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                     val=val_metrics,val_by_period=summarize_by_period(val_records,len(counts)),
                     test_evaluated=False,scope=protocol['data_scope'],limitations=protocol['limitations'])
        json_save(out/'results.json',results)
        json_save(out/'status.json',dict(status='complete',best_epoch=checkpoint['epoch'],epochs_completed=len(history),
                                       elapsed_seconds=results['elapsed_seconds'],test_evaluated=False))
        print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)
        return
    test=SpeciesDataset(split_rows['test'],cache_limit=config['cache_limit_per_split'])
    test_loader=DataLoader(test,batch_size=protocol['batch_size'],shuffle=False,num_workers=0,pin_memory=True)
    test_metrics,test_records=evaluate(model,test_loader,device,protocol['batch_pause_seconds'],len(counts))
    for name,records in [('val_predictions',val_records),('test_predictions',test_records)]:
        json_save(out/(name+'.json'),records)
    results=dict(classes=protocol['classes'],best_epoch=checkpoint['epoch'],epochs_completed=len(history),
                 elapsed_seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                 val=val_metrics,test=test_metrics,test_by_period=summarize_by_period(test_records,len(counts)),
                 scope=protocol['data_scope'],limitations=protocol['limitations'])
    json_save(out/'results.json',results)
    json_save(out/'status.json',dict(status='complete',best_epoch=checkpoint['epoch'],epochs_completed=len(history),
                                   elapsed_seconds=results['elapsed_seconds']))
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


