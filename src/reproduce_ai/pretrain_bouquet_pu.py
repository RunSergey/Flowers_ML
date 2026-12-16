"""Pretrain the crop classifier on weak, partial flower labels from whole bouquets."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from audit import fingerprint, read_csv
from train import build_model, pixels, seed_all


class BouquetDataset(Dataset):
    def __init__(self, data, bouquets, labels, size, training):
        self.data, self.bouquets, self.size, self.training = data, bouquets, size, training
        self.images, self.targets = [], []
        for row in bouquets:
            with Image.open(data / row["image_path"]) as raw:
                image=ImageOps.exif_transpose(raw).convert("RGB")
                self.images.append(ImageOps.pad(image,(size,size),method=Image.Resampling.BILINEAR,
                                                color=(124,116,104)))
            self.targets.append(labels[row["bouquet_id"]])
        self.augment=T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomRotation(12,interpolation=T.InterpolationMode.BILINEAR,fill=(124,116,104)),
            T.ColorJitter(brightness=.12,contrast=.12,saturation=.12,hue=.01),
            T.PILToTensor(),
        ])

    def __len__(self): return len(self.bouquets)

    def __getitem__(self,index):
        image=self.images[index]
        x=self.augment(image) if self.training else T.PILToTensor()(image)
        return x,torch.as_tensor(self.targets[index],dtype=torch.float32)


def pu_risk(logits, observed, priors):
    """Non-negative PU risk; zero entries are unlabelled, never explicit negatives."""
    risks=[]
    for c in range(logits.shape[1]):
        positives=observed[:,c].bool()
        if not positives.any():
            continue
        positive_logits=logits[positives,c]
        pi=priors[c]
        positive_risk=pi*torch.nn.functional.softplus(-positive_logits).mean()
        negative_risk=torch.nn.functional.softplus(logits[:,c]).mean()-pi*torch.nn.functional.softplus(positive_logits).mean()
        risks.append(positive_risk+negative_risk.clamp_min(0.))
    if not risks:
        raise RuntimeError("No confirmed positive bouquet labels in this batch")
    return torch.stack(risks).mean()


def main(args):
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda":
        torch.cuda.set_per_process_memory_fraction(.65)
    args.out.mkdir(parents=True,exist_ok=False)
    train=read_csv(args.data/"train.csv")
    crops=read_csv(args.data/"train_crop_bouquets.csv")
    compositions=read_csv(args.data/"train_bouquet_composition.csv")
    classes=read_csv(args.data/"classes.csv")
    fold_by_bouquet={}
    for row in train:
        bouquet=next(c["bouquet_id"] for c in crops if c["Id"]==row["Id"])
        fold=int(row["fold"])
        if bouquet in fold_by_bouquet and fold_by_bouquet[bouquet]!=fold:
            raise ValueError(f"Bouquet {bouquet} spans folds")
        fold_by_bouquet[bouquet]=fold
    labels={}
    label_ids=[c["label_id"] for c in classes]
    for row in compositions:
        labels[row["bouquet_id"]]=np.asarray([int(row[label_id]) for label_id in label_ids],dtype=np.float32)
    fit=[r for r in compositions if fold_by_bouquet[r["bouquet_id"]]!=args.fold]
    val=[r for r in compositions if fold_by_bouquet[r["bouquet_id"]]==args.fold]
    train_labels=np.stack([labels[r["bouquet_id"]] for r in fit])
    # Confirmed-positive frequencies are conservative priors because composition labels are incomplete.
    priors=np.clip(train_labels.mean(0),.005,.5)
    ds=BouquetDataset(args.data,fit,labels,args.size,training=True)
    dl=DataLoader(ds,batch_size=args.batch,shuffle=True,num_workers=args.workers,
                  pin_memory=True,persistent_workers=args.workers>0)
    config={"model":"resnet18","width":32,"size":args.size,"fold":args.fold,
            "weights":None,"pretraining":"positive_unlabelled_bouquet_composition",
            "seed":args.seed,"epochs":args.epochs,"batch":args.batch,
            "steps_per_epoch":len(dl),"data_fingerprint":fingerprint(args.data),
            "positive_prior":priors.tolist(),
            "label_note":"Known positives from annotated/catalog composition; zero means unconfirmed and is treated as unlabelled."}
    (args.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    model=build_model({"model":"resnet18"}).to(device=device,memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02)
    prior_tensor=torch.as_tensor(priors,device=device)
    total=args.epochs*len(dl); warmup=min(3*len(dl),total//10)
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); running=0.
        random.seed(args.seed+epoch)
        for step,(x,y) in enumerate(dl):
            global_step=(epoch-1)*len(dl)+step
            lr_factor=(global_step+1)/max(1,warmup) if global_step<warmup else .01+.99*(1+math.cos(math.pi*(global_step-warmup)/max(1,total-warmup)))/2
            optimizer.param_groups[0]["lr"]=args.lr*lr_factor
            x=pixels(x,device); y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
                logits=model(x)
                loss=pu_risk(logits,y,prior_tensor)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite positive-unlabelled risk")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step(); running+=float(loss.detach())
        history.append({"epoch":epoch,"pu_risk":running/len(dl)})
        (args.out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        print(json.dumps(history[-1]),flush=True)
    state={"model":model.state_dict(),"config":{"model":"resnet18","width":32,"fold":args.fold,
            "weights":None,"data_fingerprint":fingerprint(args.data)},"epoch":args.epochs,
            "kind":"bouquet_pu_pretrain","metrics":{"final_pu_risk":history[-1]["pu_risk"]}}
    torch.save(state,args.out/"best.pt")
    print(json.dumps({"finished":True,"train_bouquets":len(fit),"validation_bouquets":len(val),
                      "checkpoint":str(args.out/"best.pt")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/raw"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fold",type=int,choices=[0,1,2],default=0)
    p.add_argument("--size",type=int,default=160)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--seed",type=int,default=1043)
    p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--threads",type=int,default=3)
    main(p.parse_args())
