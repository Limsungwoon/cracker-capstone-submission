"""BCL256 CSWinUNETR: stripe -> 7x7 shifted square-window attention ONLY.

Default: SQUARE_W7 fine-tuning from the ORIGINAL CSWinUNETR val-best epoch39.
This follows previous E0-FT recipe: Adam lr1e-5, batch4, BCE+samplewise Dice,
FP32, no augmentation, seed42, EarlyStopping patience10, best val GLOBAL Dice.
Existing E0 reference is loaded from past validation outputs for a quick comparison.
Train/Validation ONLY during training; test is an explicit separate --evaluate-test mode.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from data import EXPECTED, get_pairs, make_loader
from metrics import combined_loss, confusion, global_scores, ExtraMetrics
from square_variant import (assert_shape_compatible, build_binary_model,
                            load_shared_checkpoint, SQUARE_WINDOWS, ORIGINAL_STRIPES)

ROOT = Path('/content/drive/MyDrive/capstone')
SOURCE_BEST = ROOT / '02_models/bcl256/paper_3models_imagenet_transfer_20261111/cswinunetr/best.pth'
THIRD_PARTY = ROOT / '04_code/bcl256/BCL256_3PaperModels_20261108/third_party'
RUN_NAME = 'cswinunetr_square_w7_from_originalbest_20261119'
PREVIOUS_CONTROL = ROOT / '03_results/bcl256/val_cswinunetr_E0FT_E1_Gate_ON_OFF_20261119/summary_metrics.csv'
FIELDS = ('epoch','train_loss','val_loss','val_precision','val_recall','val_iou',
          'val_dice','tp','fp','fn','tn','best_epoch','best_val_dice','stale_epochs',
          'epoch_seconds','train_seconds','validation_seconds','gpu_peak_gb')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(obj, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def atomic_torch(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)


def atomic_csv(rows,path,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(rows[0]) if rows else []
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state():
    d=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state())
    if torch.cuda.is_available():d['cuda']=torch.cuda.get_rng_state_all()
    return d


def restore_rng(d):
    random.setstate(d['python']);np.random.set_state(d['numpy']);torch.set_rng_state(d['cpu'])
    if torch.cuda.is_available() and 'cuda' in d:torch.cuda.set_rng_state_all(d['cuda'])


def prepare_splits_from_zip(zip_path,cache_root,splits):
    """Read ZIP central directory; extract ONLY explicitly requested splits.

    During normal training splits=('train','validation'); test bytes never read.
    """
    zip_path=Path(zip_path);cache_root=Path(cache_root)
    if not zip_path.is_file():raise FileNotFoundError(f'Dataset ZIP missing: {zip_path}')
    cache_root.mkdir(parents=True,exist_ok=True)
    complete=True
    for split in splits:
        try:get_pairs(cache_root/split,EXPECTED[split])
        except (ValueError,FileNotFoundError):complete=False
    if complete:
        print('[LOCAL CACHE VERIFIED]',cache_root,', '.join(splits),flush=True)
        return cache_root
    local_zip=cache_root.parent/(cache_root.name+'_source.zip')
    if not local_zip.is_file() or local_zip.stat().st_size!=zip_path.stat().st_size:
        print('[ONE-TIME COPY ZIP] Drive -> Colab local SSD',flush=True)
        temp=local_zip.with_suffix('.tmp')
        with zip_path.open('rb') as src,temp.open('wb') as dst:
            with tqdm(total=zip_path.stat().st_size,desc='Copy dataset ZIP',unit='B',unit_scale=True) as bar:
                while True:
                    buf=src.read(4*1024*1024)
                    if not buf:break
                    dst.write(buf);bar.update(len(buf))
        os.replace(temp,local_zip)
    with zipfile.ZipFile(local_zip,'r') as z:
        for split in splits:
            try:
                get_pairs(cache_root/split,EXPECTED[split]);print('[CACHE REUSED]',split,flush=True);continue
            except (ValueError,FileNotFoundError):pass
            prefix=f'BridgeCrack_256/{split}/'
            entries=[]
            for item in z.infolist():
                if not item.filename.startswith(prefix) or item.is_dir():continue
                rel=item.filename[len(prefix):]
                parts=Path(rel).parts
                if len(parts)!=2 or parts[0] not in ('img','lbl'):
                    raise RuntimeError('Unexpected archive path '+item.filename)
                if (parts[0]=='img' and not parts[1].endswith('.jpg')) or (parts[0]=='lbl' and not parts[1].endswith('.png')):
                    raise RuntimeError('Unexpected archive extension '+item.filename)
                entries.append((item,rel))
            if len(entries)!=2*EXPECTED[split]:
                raise RuntimeError(f'{split}: expected {2*EXPECTED[split]} files, got {len(entries)}')
            temp=cache_root/(split+'_incomplete')
            if temp.exists():shutil.rmtree(temp)
            for sub in ('img','lbl'):(temp/sub).mkdir(parents=True,exist_ok=True)
            for member,rel in tqdm(entries,desc=f'Extract {split}',dynamic_ncols=True):
                with z.open(member) as src,(temp/rel).open('wb') as dst:shutil.copyfileobj(src,dst)
            get_pairs(temp,EXPECTED[split])
            target=cache_root/split
            if target.exists():shutil.rmtree(target)
            temp.rename(target)
    for split in splits:get_pairs(cache_root/split,EXPECTED[split])
    print('[DATA READY]',{k:EXPECTED[k] for k in splits},flush=True)
    return cache_root


def evaluate(model,loader,device,amp,tag,extra=False):
    model.eval();acc=[0,0,0,0];total_loss=0.;n=0;details=ExtraMetrics() if extra else None
    with torch.inference_mode():
        for x,y,stems in tqdm(loader,desc=tag,dynamic_ncols=True,leave=False):
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            with torch.autocast(device_type='cuda',enabled=amp and device.type=='cuda'):
                logits=model(x);loss=combined_loss(logits,y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite validation loss')
            n+=len(x);total_loss+=float(loss.detach())*len(x)
            vals=confusion(logits,y,threshold=0.5)
            for i in range(4):acc[i]+=vals[i]
            if details:
                pp=(torch.sigmoid(logits)>0.5).cpu().numpy()[:,0]
                gg=(y>0.5).cpu().numpy()[:,0]
                for i,stem in enumerate(stems):details.add(pp[i],gg[i],stem)
    out=dict(loss=total_loss/n,**global_scores(*acc))
    if details:out['extra']=details.summary()
    return out


def metrics_flat(m,variant,epoch):
    extra=m.get('extra',{}); thin=extra.get('skeleton_recall',{})
    return dict(model=variant,best_epoch=epoch,precision=m['precision'],
                recall=m['recall'],iou=m['iou'],dice=m['dice'],
                tp=m['tp'],fp=m['fp'],fn=m['fn'],tn=m['tn'],
                skeleton_recall_le_2=thin.get('le_2'),
                skeleton_recall_2_to_4=thin.get('2_to_4'),
                skeleton_recall_4_to_8=thin.get('4_to_8'),
                skeleton_recall_gt_8=thin.get('gt_8'),
                cldice=extra.get('cldice_hard_global'))


def compare_reference(args,new_summary):
    rows=[]
    if args.previous_control.is_file():
        with args.previous_control.open('r',encoding='utf-8-sig',newline='') as f:
            for old in csv.DictReader(f):
                if old.get('arm')=='E0_FT' and float(old.get('threshold','0.5'))==0.5:
                    vals=dict(model='E0_FT_PREVIOUS_VALIDATION',best_epoch='previous checkpoint')
                    for key in ('precision','recall','iou','dice','fp','fn','tp','tn',
                                'skeleton_recall_le_2','skeleton_recall_2_to_4',
                                'skeleton_recall_4_to_8','skeleton_recall_gt_8','cldice'):
                        v=old.get(key,'')
                        vals[key]=float(v) if v not in ('',None) else None
                    rows.append(vals)
                    break
    rows.append(metrics_flat(new_summary['metrics'],args.variant,new_summary['best_epoch']))
    atomic_csv(rows,args.results/'square_vs_previous_E0_validation.csv')
    if len(rows)==2:
        old,new=rows
        diff={k:(new[k]-old[k]) for k in ('dice','iou','precision','recall','fp','fn',
                                         'skeleton_recall_le_2','cldice')
              if new.get(k) is not None and old.get(k) is not None}
        atomic_json({'note':'Comparison to earlier E0-FT run, not a simultaneously retrained stripe control. Same original source best and intended recipe.',
                     'square_minus_previous_E0':diff,'best_val_epoch':new_summary['best_epoch']},
                    args.results/'square_vs_previous_E0_delta.json')
        print('[COMPARISON WITH EXISTING E0] (Validation only; independent historical control)')
        for k,v in diff.items():print(' ',k,round(v,6))
    else:
        print('[CONTROL REFERENCE NOT FOUND] Square Validation result saved; use --variant stripe in a separate run for new paired control.')


def config_for(args):
    local=Path(__file__).parent
    return {'run_name':args.run_name,'variant':args.variant,
            'source_best':str(args.source_best),'source_sha256':sha256(args.source_best),
            'original_best_epoch':39,'source_commit':'d23a5618d9a924a041c20dace5db394032521e02',
            'third_party_source_sha256':sha256(args.third_party/'CSWinUNETR/cswinunetr/models/attention.py'),
            'attention_geometry':'square 7x7 shifted 3' if args.variant=='square' else 'original CSWin cross-shaped stripes',
            'windows':list(SQUARE_WINDOWS if args.variant=='square' else ORIGINAL_STRIPES),
            'unchanged':['two attention branches','Q','MultiScaleKV','LePE','SDSConv',
                         'MLP','decoder','BCEWithLogits+samplewise SoftDice'],
            'batch_size':args.batch_size,'accumulate':args.accumulate,'lr':args.lr,
            'seed':args.seed,'epochs':args.epochs,'patience':args.patience,
            'amp':args.amp,'weight_decay':0.0,'augmentation':'none',
            'input_size':[256,256], 'splits':['train','validation'],
            'train_count':8789,'validation_count':1099,'test_accessed':False,
            'threshold':0.5,'best_rule':'Validation global micro Dice maximum; initial epoch0 is eligible',
            'code_sha256':{f:sha256(local/f) for f in ('train_square_window.py','square_variant.py','data.py','metrics.py')}}


def make_model(args,device,source=False):
    seed_all(args.seed)
    model=build_binary_model(args.third_party,variant=args.variant,device=device,
                             use_checkpoint=True)
    if source:load_shared_checkpoint(model,args.source_best)
    return model


def smoke(args,device,data_root):
    audit=assert_shape_compatible(args.third_party)
    audit['source_best_sha256']=sha256(args.source_best)
    print('[ATTENTION PATCH AUDIT]',audit,flush=True)
    loader=make_loader(data_root,'validation',1,args.workers,args.seed)
    model=make_model(args,device,source=True)
    x,y,_=next(iter(loader));x=x.to(device)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device_type='cuda',enabled=args.amp and device.type=='cuda'):
            logits=model(x)
    assert logits.shape==(1,1,256,256),logits.shape
    assert torch.isfinite(logits).all(),'NaN/Inf in square model'
    audit.update({'forward_smoke_passed':True,'logit_shape':list(logits.shape),
                  'logit_mean':float(logits.mean().cpu()),
                  'logit_std':float(logits.std().cpu())})
    atomic_json(audit,args.results/'attention_shape_and_forward_audit.json')
    del model,loader
    if device.type=='cuda':torch.cuda.empty_cache()
    print('[SMOKE TEST PASSED] strict checkpoint loaded, 256x256 forward finite',flush=True)


def train(args,device,data_root):
    model_dir=args.model_dir;results=args.results
    model_dir.mkdir(parents=True,exist_ok=True);results.mkdir(parents=True,exist_ok=True)
    best=model_dir/'best.pth';last=model_dir/'last_checkpoint.pth';done=results/'completed.json'
    cfg=config_for(args);cfgpath=results/'run_config.json'
    if cfgpath.is_file():
        if json.loads(cfgpath.read_text())!=cfg:raise RuntimeError('Existing run configuration differs. Change --run-name or restore original settings.')
    else:atomic_json(cfg,cfgpath)
    if done.is_file():
        if not best.is_file():raise FileNotFoundError('Completed run missing best checkpoint')
        print('[ALREADY COMPLETED]',done);return
    val_loader=make_loader(data_root,'validation',args.batch_size,args.workers,args.seed)
    if last.is_file():
        print('[RESUME]',last,flush=True)
        model=make_model(args,device,source=False)
        optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
        scaler=torch.amp.GradScaler('cuda',enabled=args.amp and device.type=='cuda')
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if ck['config']!=cfg:raise RuntimeError('Checkpoint configuration mismatch')
        model.load_state_dict(ck['model'],strict=True)
        optimizer.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
        start=ck['epoch']+1;best_epoch=ck['best_epoch'];best_dice=ck['best_dice']
        stale=ck['stale'];history=ck['history'];restore_rng(ck['rng'])
    else:
        print('[INIT] SQUARE and prior E0 originate from SAME ORIGINAL CSWinUNETR Best epoch39',flush=True)
        model=make_model(args,device,source=True)
        optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
        scaler=torch.amp.GradScaler('cuda',enabled=args.amp and device.type=='cuda')
        seed_all(args.seed)
        initial=evaluate(model,val_loader,device,args.amp,'SQUARE epoch0 validation')
        best_epoch=0;best_dice=initial['dice'];stale=0;history=[];start=1
        atomic_json({'split':'validation','epoch':0,'metrics':initial,
                     'source_epoch':39,'source_checkpoint':str(args.source_best)},
                    results/'source_epoch0_validation.json')
        atomic_torch(model.state_dict(),best)
        atomic_torch(dict(config=cfg,epoch=0,model=model.state_dict(),optimizer=optimizer.state_dict(),
                          scaler=scaler.state_dict(),best_epoch=0,best_dice=best_dice,
                          stale=0,history=[],rng=rng_state()),last)
        print('[EPOCH 0] New square-window initial Val Dice',best_dice,flush=True)
    reason='early_stopping' if stale>=args.patience else 'max_epochs'
    for epoch in (range(start,args.epochs+1) if stale<args.patience else range(0)):
        t_epoch=time.monotonic()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        model.train();optimizer.zero_grad(set_to_none=True)
        train_loader=make_loader(data_root,'train',args.batch_size,args.workers,args.seed+epoch)
        t_train=time.monotonic();total_loss=0.;count=0
        bar=tqdm(train_loader,desc=f'{args.variant} E{epoch:03d}/{args.epochs:03d}',leave=False,dynamic_ncols=True)
        for i,(x,y,_) in enumerate(bar,1):
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            with torch.autocast(device_type='cuda',enabled=args.amp and device.type=='cuda'):
                logit=model(x);loss=combined_loss(logit,y)
            if not torch.isfinite(loss):raise RuntimeError(f'Non-finite train loss epoch {epoch} batch {i}')
            scaler.scale(loss/args.accumulate).backward()
            if i%args.accumulate==0 or i==len(train_loader):
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            count+=len(x);total_loss+=float(loss.detach())*len(x)
            if i%40==0 or i==len(train_loader):
                bar.set_postfix(loss=f'{total_loss/count:.4f}',best=f'{best_dice:.5f}',stale=f'{stale}/{args.patience}')
        train_seconds=time.monotonic()-t_train
        t_val=time.monotonic()
        val=evaluate(model,val_loader,device,args.amp,f'{args.variant} E{epoch:03d} VALIDATION')
        val_seconds=time.monotonic()-t_val
        if val['dice']>best_dice+1e-10:
            best_epoch=epoch;best_dice=val['dice'];stale=0
            atomic_torch(model.state_dict(),best)
            atomic_json(dict(best_epoch=best_epoch,best_validation_dice=best_dice,
                             source_epoch=39,selected_using='validation only',test_evaluated=False),
                        results/'best_metadata.json')
            improved=True
        else:
            stale+=1;improved=False
        row=dict(epoch=epoch,train_loss=total_loss/count,val_loss=val['loss'],
                 val_precision=val['precision'],val_recall=val['recall'],
                 val_iou=val['iou'],val_dice=val['dice'],tp=val['tp'],fp=val['fp'],
                 fn=val['fn'],tn=val['tn'],best_epoch=best_epoch,
                 best_val_dice=best_dice,stale_epochs=stale,
                 epoch_seconds=round(time.monotonic()-t_epoch,2),
                 train_seconds=round(train_seconds,2),validation_seconds=round(val_seconds,2),
                 gpu_peak_gb=(round(torch.cuda.max_memory_allocated(device)/1024**3,3)
                              if device.type=='cuda' else 0))
        history.append(row);atomic_csv(history,results/'train_history.csv',FIELDS)
        atomic_torch(dict(config=cfg,epoch=epoch,model=model.state_dict(),
                          optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                          best_epoch=best_epoch,best_dice=best_dice,stale=stale,
                          history=history,rng=rng_state()),last)
        print(f'[E{epoch:03d}] Val Dice {val["dice"]:.6f} FP {val["fp"]:,} FN {val["fn"]:,} '
              f'best {best_dice:.6f}@{best_epoch} stale {stale}/{args.patience} '
              f'elapsed {row["epoch_seconds"]:.0f}s {"NEW BEST" if improved else ""}',flush=True)
        del train_loader
        if stale>=args.patience:
            reason='early_stopping';print('[EARLY STOPPING]',epoch,flush=True);break
    model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)
    detailed=evaluate(model,val_loader,device,args.amp,'BEST validation + skeleton/clDice',extra=True)
    if abs(detailed['dice']-best_dice)>1e-7:raise RuntimeError('Best checkpoint validation mismatch')
    summary=dict(split='validation',variant=args.variant,best_epoch=best_epoch,
                 source_epoch=39,threshold=0.5,metrics=detailed,test_evaluated=False)
    atomic_json(summary,results/'best_validation_summary.json')
    atomic_csv([metrics_flat(detailed,args.variant,best_epoch)],results/'best_validation_metrics.csv')
    atomic_json(dict(variant=args.variant,best_epoch=best_epoch,
                     last_epoch=(history[-1]['epoch'] if history else 0),
                     best_validation_dice=best_dice,stop_reason=reason,
                     checkpoint=str(best),test_evaluated=False,
                     finished_utc=datetime.now(timezone.utc).isoformat()),done)
    compare_reference(args,summary)
    print('[TRAIN COMPLETE] best epoch',best_epoch,'Val Dice',best_dice,flush=True)


def final_test(args,device):
    best=args.model_dir/'best.pth';done=args.results/'completed.json'
    if not done.is_file() or not best.is_file():
        raise RuntimeError('Finish training and review Validation before one-time test')
    out=args.results/'one_time_final_test_summary.json'
    if out.is_file():
        print('[TEST ALREADY EVALUATED] Existing result:',out);return
    data_root=prepare_splits_from_zip(args.drive_root/'01_dataset/BridgeCrack_256.zip',
                                      args.cache_root,('test',))
    loader=make_loader(data_root,'test',args.batch_size,args.workers,args.seed)
    model=make_model(args,device,source=False)
    model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True),strict=True)
    result=evaluate(model,loader,device,args.amp,'ONE-TIME TEST',extra=True)
    data=dict(variant=args.variant,split='test',selection='best Validation global Dice',
              best_epoch=json.loads(done.read_text())['best_epoch'],threshold=0.5,
              test_evaluated=True,metrics=result)
    atomic_json(data,out)
    atomic_csv([metrics_flat(result,args.variant,data['best_epoch'])],args.results/'one_time_final_test_metrics.csv')
    print('[ONE-TIME TEST COMPLETE]',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drive-root',type=Path,default=ROOT)
    p.add_argument('--third-party',type=Path,default=THIRD_PARTY)
    p.add_argument('--source-best',type=Path,default=SOURCE_BEST)
    p.add_argument('--previous-control',type=Path,default=PREVIOUS_CONTROL)
    p.add_argument('--run-name',default=RUN_NAME)
    p.add_argument('--variant',choices=['square','stripe'],default='square')
    p.add_argument('--cache-root',type=Path,default=Path('/content/BCL256_trainval_local'))
    p.add_argument('--epochs',type=int,default=150)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--accumulate',type=int,default=1)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--amp',action='store_true',help='OFF by default to match original E0 FP32')
    p.add_argument('--device',default='cuda')
    p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--evaluate-test',action='store_true')
    args=p.parse_args()
    if args.lr<=0 or min(args.epochs,args.patience,args.batch_size,args.accumulate)<=0 or args.workers<0:
        p.error('Invalid training configuration')
    if args.variant=='stripe' and args.run_name==RUN_NAME:
        p.error('Stripe control must have a different --run-name to avoid overwriting square results')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is unavailable: Runtime > Change runtime type > L4/T4')
    device=torch.device(args.device)
    args.drive_root=args.drive_root.resolve();args.third_party=args.third_party.resolve()
    args.source_best=args.source_best.resolve()
    args.model_dir=args.drive_root/'02_models/bcl256'/args.run_name/args.variant.upper()
    args.results=args.drive_root/'03_results/bcl256'/args.run_name/args.variant.upper()
    args.results.mkdir(parents=True,exist_ok=True)
    commit=args.third_party/'CSWinUNETR/_UPSTREAM_COMMIT.txt'
    if not commit.is_file() or commit.read_text().strip()!='d23a5618d9a924a041c20dace5db394032521e02':
        raise RuntimeError('Original CSWinUNETR upstream version differs; refusing unsafe comparison')
    if not args.source_best.is_file():raise FileNotFoundError(args.source_best)
    print('[MODE]',args.variant,'[GPU]',torch.cuda.get_device_name(0) if device.type=='cuda' else device,
          '[SPLIT]', 'test once' if args.evaluate_test else 'Train/Validation only',flush=True)
    if args.evaluate_test:
        final_test(args,device);return
    root=prepare_splits_from_zip(args.drive_root/'01_dataset/BridgeCrack_256.zip',
                                 args.cache_root,('train','validation'))
    if args.smoke_only:smoke(args,device,root);return
    if not (args.results/'attention_shape_and_forward_audit.json').is_file():
        smoke(args,device,root)
    train(args,device,root)

if __name__=='__main__':main()
