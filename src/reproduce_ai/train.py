"""Isolated scratch-only flower experiments. No external weights or images."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import resnet18, resnet50

from audit import read_csv


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y, pred, classes=30):
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (y, pred), 1)
    support = matrix.sum(1)
    present = support > 0
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(classes), where=present)
    return {"balanced_accuracy": float(recall[present].mean()),
            "accuracy": float(matrix.trace() / matrix.sum()),
            "recall": recall.tolist(), "support": support.tolist(),
            "confusion": matrix.tolist()}


def compact_metrics(result):
    """Keep class recall/support in JSON; omit the large redundant matrix."""
    return {key:value for key,value in result.items() if key!="confusion"}


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.net(x) + self.skip(x))


class SmallResNet(nn.Module):
    def __init__(self, width=32, classes=30):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        layers = []
        cin = width
        for i in range(4):
            cout = width * 2 ** i
            layers.extend([Block(cin, cout, 1 if i == 0 else 2), Block(cout, cout)])
            cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():
            if isinstance(m, Block):
                nn.init.zeros_(m.net[-1].weight)

    def forward(self, x):
        return self.fc(self.pool(self.features(self.stem(x))).flatten(1))


def soft_color_profile(x):
    """Six soft proportions: five hue regions and an achromatic/dark region.

    Input is the model's RGB tensor in [-1, 1]. The profile uses only its
    pixels, never class labels or information about the validation set.
    """
    with torch.no_grad():
        rgb = torch.nn.functional.adaptive_avg_pool2d(x.float(), (32, 32)).add(1).mul(.5).clamp(0, 1)
        r, g, b = rgb.unbind(1)
        high, channel = rgb.max(1)
        low = rgb.min(1).values
        delta = high - low
        safe = delta.clamp_min(1e-6)
        hue = torch.where(channel == 0, (g - b) / safe,
                          torch.where(channel == 1, (b - r) / safe + 2, (r - g) / safe + 4))
        hue = torch.remainder(hue / 6, 1)
        centers = hue.new_tensor([0.00, 0.14, 0.34, 0.59, 0.82]).view(1, 5, 1, 1)
        chromatic = (delta / high.clamp_min(1e-6)).clamp(0, 1) * (high * 2).clamp(0, 1)
        affinity = torch.softmax(4 * torch.cos(2 * math.pi * (hue[:, None] - centers)), dim=1)
        profile = torch.cat((affinity * chromatic[:, None], (1 - chromatic)[:, None]), dim=1)
        coords = torch.linspace(-1, 1, 32, device=x.device)
        weight = torch.exp(-((coords[:, None] ** 2 + coords[None, :] ** 2) / (2 * .7 ** 2)))
        return (profile * weight).sum((2, 3)) / weight.sum()


class ColorConditionedModel(nn.Module):
    """Keep every class available; learn a zero-initialized color correction."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.color_logits = nn.Linear(6, 30, bias=False)
        nn.init.zeros_(self.color_logits.weight)

    def forward(self, x):
        return self.backbone(x) + self.color_logits(soft_color_profile(x))


def build_model(config):
    name = config["model"]
    if name == "small":
        model = SmallResNet(config["width"])
    elif name == "resnet18_smallstem":
        model = resnet18(weights=None, num_classes=30, zero_init_residual=True)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
    else:
        model = {"resnet18": resnet18, "resnet50": resnet50}[name](
            weights=None, num_classes=30, zero_init_residual=True)
    return ColorConditionedModel(model) if config.get("color_conditioning", False) else model


class Flowers(Dataset):
    def __init__(self, data, rows, size, augment="none", resize="pad", context=0.0,
                 variant_dir=None, variant_probability=0.0, noise_occlusion=False,
                 noise_augmentation=False, occlusion_augmentation=False,
                 bbox_jitter=0.0):
        self.rows, self.size = rows, size
        self.images = []
        self.variants = []
        self.variant_probability = variant_probability
        self.noise_augmentation = noise_occlusion or noise_augmentation
        self.occlusion_augmentation = noise_occlusion or occlusion_augmentation
        self.context_images = []
        self.context = context
        self.bbox_jitter_images = []
        self.bbox_jitter = bbox_jitter
        self.resize = resize
        # Cache only decoded/resized pixels; each access creates new random augmentation.
        side = size if augment == "none" else round(size * 1.15)
        need_bouquets = bool(context or bbox_jitter)
        crops = {r["Id"]: r for r in read_csv(data / "train_crop_bouquets.csv")} if need_bouquets else {}
        compositions = {r["bouquet_id"]: r for r in read_csv(data / "train_bouquet_composition.csv")} if need_bouquets else {}
        rng = random.Random(1043)
        for r in rows:
            folder = "train" if "Target" in r else "test"
            with Image.open(data / folder / (r["Id"] + ".jpg")) as raw:
                self.images.append(self.resize_image(ImageOps.exif_transpose(raw).convert("RGB"), side))
            variant_path = Path(variant_dir) / (r["Id"] + ".jpg") if variant_dir else None
            if variant_path and variant_path.exists():
                with Image.open(variant_path) as raw:
                    self.variants.append(self.resize_image(ImageOps.exif_transpose(raw).convert("RGB"), side))
            else:
                self.variants.append(None)
            if need_bouquets:
                crop = crops[r["Id"]]
                with Image.open(data / compositions[crop["bouquet_id"]]["image_path"]) as raw:
                    im = ImageOps.exif_transpose(raw).convert("RGB")
                    x0,y0,x1,y1 = (int(crop[k]) for k in ("x_min","y_min","x_max","y_max"))
                    bw,bh=x1-x0,y1-y0
                    if context:
                        dx,dy=bw*context,bh*context
                        box=(max(0,int(x0-dx)),max(0,int(y0-dy)),min(im.width,int(x1+dx)),min(im.height,int(y1+dy)))
                        self.context_images.append(self.resize_image(im.crop(box), side))
                    if bbox_jitter:
                        variants=[]
                        for _ in range(2):
                            scale=rng.uniform(1.0-bbox_jitter,1.0+bbox_jitter)
                            cx=(x0+x1)/2+rng.uniform(-bbox_jitter,bbox_jitter)*bw
                            cy=(y0+y1)/2+rng.uniform(-bbox_jitter,bbox_jitter)*bh
                            jw,jh=bw*scale,bh*scale
                            box=(max(0,int(cx-jw/2)),max(0,int(cy-jh/2)),
                                 min(im.width,int(cx+jw/2)),min(im.height,int(cy+jh/2)))
                            if box[2]>box[0] and box[3]>box[1]:
                                variants.append(self.resize_image(im.crop(box), side))
                        self.bbox_jitter_images.append(variants)
        light = [T.Resize((size,size)), T.RandomHorizontalFlip(),
                 T.RandomAffine(20, translate=(.06,.06), scale=(.85,1.15),
                                interpolation=T.InterpolationMode.BILINEAR, fill=(124,116,104)),
                 T.ColorJitter(.15,.15,.15,.015)]
        strong = [T.RandomResizedCrop(size, scale=(.65,1.), ratio=(.8,1.25)),
                  T.RandomHorizontalFlip(), T.RandomVerticalFlip(.3),
                  T.RandomRotation(35, interpolation=T.InterpolationMode.BILINEAR, fill=(124,116,104)),
                  T.ColorJitter(.2,.2,.2,.02)]
        strong_gray = strong + [T.RandomGrayscale(p=.2)]
        gentle = [T.RandomResizedCrop(size, scale=(.9,1.), ratio=(.9,1.1)),
                  T.RandomHorizontalFlip(),
                  T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR, fill=(124,116,104)),
                  T.ColorJitter(.1,.1,.1,.01)]
        self.transform = T.Compose((light if augment == "light" else strong if augment == "strong"
                                    else strong_gray if augment == "strong_gray"
                                    else gentle if augment == "gentle"
                                    else [T.Resize((size,size))]) + [T.PILToTensor()])

    def resize_image(self, image, side):
        if self.resize == "stretch":
            return image.resize((side,side), Image.Resampling.BILINEAR)
        return ImageOps.pad(image, (side,side), method=Image.Resampling.BILINEAR, color=(124,116,104))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        use_context = self.context and random.random() < .5
        use_variant = self.variants[i] is not None and random.random() < self.variant_probability
        use_jitter = bool(self.bbox_jitter_images and self.bbox_jitter_images[i]) and random.random() < .5
        if use_jitter:
            im=random.choice(self.bbox_jitter_images[i])
        else:
            im = self.context_images[i] if use_context else self.variants[i] if use_variant else self.images[i]
        x = self.transform(im)
        if self.noise_augmentation or self.occlusion_augmentation:
            x = x.float()
            if self.noise_augmentation and random.random() < .5:
                x = (x + torch.randn_like(x) * 5.0).clamp_(0, 255)
            if self.occlusion_augmentation and random.random() < .5:
                h, w = x.shape[-2:]
                area = random.uniform(.03, .10) * h * w
                ratio = random.uniform(.5, 2.)
                rh, rw = min(h, int(math.sqrt(area / ratio))), min(w, int(math.sqrt(area * ratio)))
                y, z = random.randrange(max(1, h-rh+1)), random.randrange(max(1, w-rw+1))
                x[:, y:y+rh, z:z+rw] = 127.0
            x = x.to(torch.uint8)
        return x, int(self.rows[i].get("Target",0))


def loader(ds, batch, workers, sampler=None, pin_memory=True):
    return DataLoader(ds,batch_size=batch,num_workers=workers,sampler=sampler,
                      pin_memory=pin_memory,persistent_workers=workers>0)


class UniqueBouquetBatchSampler(torch.utils.data.Sampler):
    """Draw class/source-balanced examples without repeating a bouquet in a batch."""
    def __init__(self, rows, data, batch_size, steps, seed, sampling_power):
        from collections import defaultdict
        self.batch_size,self.steps,self.seed=batch_size,steps,seed
        attrs={r["Id"]:r["dataset_tag"] for r in read_csv(data/"train_attributes.csv")}
        groups={r["Id"]:r["bouquet_id"] for r in read_csv(data/"train_crop_bouquets.csv")}
        counts=np.bincount([int(r["Target"]) for r in rows],minlength=30)
        self.class_weights=np.maximum(counts,1).astype(float)**(-sampling_power)
        self.pools=defaultdict(lambda:defaultdict(list))
        for i,r in enumerate(rows):
            key=(int(r["Target"]),attrs[r["Id"]])
            self.pools[key][groups[r["Id"]]].append(i)
        self.targets=sorted({key[0] for key in self.pools})
        self.sources=sorted({key[1] for key in self.pools})
        self.bouquet_keys=defaultdict(list)
        for key,by_bouquet in self.pools.items():
            for bouquet in by_bouquet:
                self.bouquet_keys[bouquet].append(key)

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng=random.Random(self.seed)
        for _ in range(self.steps):
            chosen=[]
            available={key:set(by_bouquet) for key,by_bouquet in self.pools.items()}
            for _ in range(self.batch_size):
                active={target:[source for source in self.sources if available[(target,source)]]
                        for target in self.targets}
                active={target:sources for target,sources in active.items() if sources}
                if not active:
                    break
                targets=list(active)
                target=rng.choices(targets,weights=[self.class_weights[t] for t in targets],k=1)[0]
                source=rng.choice(active[target])
                bouquet=rng.choice(tuple(available[(target,source)]))
                chosen.append(rng.choice(self.pools[(target,source)][bouquet]))
                for key in self.bouquet_keys[bouquet]:
                    available[key].discard(bouquet)
            yield chosen


def pixels(x, device):
    return x.to(device=device,dtype=torch.float32,memory_format=torch.channels_last,
                non_blocking=True).div_(127.5).sub_(1.)


@torch.inference_mode()
def predict(model, dl, device, flip=False):
    model.eval()
    result=[]
    for x,_ in dl:
        x=pixels(x,device)
        with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
            p=model(x).float().softmax(1)
            if flip:
                p=(p+model(x.flip(-1)).float().softmax(1))/2
        result.append(p.cpu().numpy())
    return np.concatenate(result)


def atomic_save(path, obj):
    temp=path.with_suffix(".tmp")
    torch.save(obj,temp)
    temp.replace(path)


def foreign_gpu_processes():
    result=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],
                          capture_output=True,text=True,check=True)
    return [int(s) for s in result.stdout.splitlines() if s.strip().isdigit() and int(s)!=os.getpid()]


def main(a):
    torch.set_num_threads(a.threads)
    seed_all(a.seed)
    torch.backends.cudnn.benchmark=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda":
        torch.cuda.set_per_process_memory_fraction(.65)
        if foreign_gpu_processes():
            raise RuntimeError("Another training process uses GPU; retry when it is free")
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/"config.json").exists():
        raise FileExistsError("Use a new run directory; existing experiments are immutable")
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(weights=None,torch_version=torch.__version__,cuda_version=torch.version.cuda,
                  data_fingerprint=json.loads((a.audit/"data_audit.json").read_text())["fingerprint"])
    config["source_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    rows=read_csv(a.data/"train.csv")
    fit=[r for r in rows if int(r["fold"])!=a.fold]
    val=[r for r in rows if int(r["fold"])==a.fold]
    if a.train_ids:
        allowed={line.strip() for line in a.train_ids.read_text().splitlines() if line.strip()}
        fit=[r for r in fit if r["Id"] in allowed]
        if len(fit)!=len(allowed):
            raise ValueError(f"Requested {len(allowed)} train ids, found {len(fit)} in non-validation folds")
    if a.overfit:
        fit=fit[:a.overfit]
        val=fit
    fit_ds=Flowers(a.data,fit,a.size,a.augment,a.resize,a.context,
                   a.variant_dir,a.variant_probability,a.noise_occlusion,
                   a.noise_augmentation,a.occlusion_augmentation,a.bbox_jitter)
    val_ds=Flowers(a.data,val,a.size,resize=a.resize)
    y=np.array([int(r["Target"]) for r in fit])
    vy=np.array([int(r["Target"]) for r in val])
    counts=np.bincount(y,minlength=30)
    weights=np.maximum(counts,1).astype(float)**-a.sampling_power
    row_weights=weights[y]
    if a.standard_weight!=1.:
        attributes={r["Id"]:r["dataset_tag"] for r in read_csv(a.data/"train_attributes.csv")}
        assert set(attributes)=={r["Id"] for r in rows}
        row_weights=row_weights*np.array([a.standard_weight if attributes[r["Id"]]=="standard" else 1.
                                         for r in fit])
    if a.bouquet_uniform:
        from collections import Counter
        original_row_weights=row_weights.copy()
        attributes={r["Id"]:r["dataset_tag"] for r in read_csv(a.data/"train_attributes.csv")}
        bouquet={r["Id"]:r["bouquet_id"] for r in read_csv(a.data/"train_crop_bouquets.csv")}
        keys=[(int(r["Target"]),attributes[r["Id"]],bouquet[r["Id"]]) for r in fit]
        image_counts=Counter((label,source) for label,source,_ in keys)
        bouquet_counts=Counter((label,source) for label,source,_ in set(keys))
        group_counts=Counter(keys)
        row_weights=row_weights*np.array([
            image_counts[key[:2]] / (bouquet_counts[key[:2]] * group_counts[key])
            for key in keys
        ])
        for pair in image_counts:
            mask=np.array([key[:2]==pair for key in keys])
            assert np.isclose(row_weights[mask].sum(),original_row_weights[mask].sum())
    if a.unique_bouquet_batches:
        batch_sampler=UniqueBouquetBatchSampler(fit,a.data,a.batch,a.steps,a.seed,a.sampling_power)
        dl=DataLoader(fit_ds,batch_sampler=batch_sampler,num_workers=a.workers,
                      pin_memory=True,persistent_workers=a.workers>0)
    else:
        sampler=WeightedRandomSampler(torch.as_tensor(row_weights),a.steps*a.batch,replacement=True,
                                      generator=torch.Generator().manual_seed(a.seed))
        dl=loader(fit_ds,a.batch,a.workers,sampler)
    vdl=loader(val_ds,a.batch*2,a.workers)
    model=build_model(config).to(device=device,memory_format=torch.channels_last)
    if a.init:
        state=torch.load(a.init,map_location="cpu",weights_only=False)
        assert state["config"]["weights"] is None
        assert state["config"]["fold"]==a.fold
        assert state["config"]["data_fingerprint"]==config["data_fingerprint"]
        model.load_state_dict(state["model"])
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.decay)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    criterion=nn.CrossEntropyLoss(label_smoothing=a.smoothing)
    best=-1.
    history=[]
    total=a.epochs*a.steps
    warmup=min(3*a.steps,total//10)
    print(json.dumps({"start":config,"fit":len(fit),"validation":len(val),
                      "parameters":sum(p.numel() for p in model.parameters())}),flush=True)
    last_planned_epoch=min(a.epochs,a.stop_after or a.epochs)
    for epoch in range(1,last_planned_epoch+1):
        if (out/"STOP").exists():
            print("STOP requested; preserved checkpoints",flush=True)
            break
        if device.type=="cuda" and foreign_gpu_processes():
            print("Another GPU job detected; exiting to free the user's GPU",flush=True)
            break
        started=time.perf_counter()
        model.train()
        running=0.
        for batch_i,(x,yb) in enumerate(dl):
            step=(epoch-1)*a.steps+batch_i
            factor=(step+1)/max(1,warmup) if step<warmup else .01+.99*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))/2
            opt.param_groups[0]["lr"]=a.lr*factor
            x=pixels(x,device)
            yb=yb.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lam=1.
            if a.mixup and random.random()<.5:
                lam=np.random.beta(a.mixup,a.mixup)
                perm=torch.randperm(len(x),device=device)
                x=lam*x+(1-lam)*x[perm]
            with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
                logits=model(x)
                loss=criterion(logits,yb) if lam==1 else lam*criterion(logits,yb)+(1-lam)*criterion(logits,yb[perm])
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                decay=min(.99,(1+step)/(10+step))
                for ep,p in zip(ema.parameters(),model.parameters()): ep.lerp_(p,1-decay)
                for eb,b in zip(ema.buffers(),model.buffers()): eb.copy_(b)
            running+=loss.detach().item()
        raw=predict(model,vdl,device)
        averaged=predict(ema,vdl,device)
        raw_m=metrics(vy,raw.argmax(1))
        ema_m=metrics(vy,averaged.argmax(1))
        chosen,prob,m=(model,raw,raw_m) if raw_m["balanced_accuracy"]>=ema_m["balanced_accuracy"] else (ema,averaged,ema_m)
        record=dict(epoch=epoch,loss=running/a.steps,raw_ba=raw_m["balanced_accuracy"],
                    ema_ba=ema_m["balanced_accuracy"],accuracy=m["accuracy"],
                    lr=opt.param_groups[0]["lr"],seconds=round(time.perf_counter()-started,2))
        history.append(record)
        if m["balanced_accuracy"]>best:
            best=m["balanced_accuracy"]
            state={"model":chosen.state_dict(),"config":config,"epoch":epoch,
                   "kind":"raw" if chosen is model else "ema","metrics":m}
            atomic_save(out/"best.pt",state)
            np.savez_compressed(out/"validation.npz",prob=prob,target=vy,ids=np.array([r["Id"] for r in val]))
            (out/"best_metrics.json").write_text(json.dumps({**compact_metrics(m),"epoch":epoch,"kind":state["kind"]},indent=2)+"\n")
        if epoch in a.save_epochs:
            atomic_save(out/f"epoch_{epoch:03}_raw.pt",{
                "model":model.state_dict(),"config":config,"epoch":epoch,"kind":"raw_fixed_epoch",
                "metrics":raw_m})
        if epoch%10==0 or epoch==last_planned_epoch:
            atomic_save(out/"last.pt",{"model":model.state_dict(),"ema":ema.state_dict(),"optimizer":opt.state_dict(),
                                        "scaler":scaler.state_dict(),"config":config,"epoch":epoch})
        (out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        print(json.dumps({**record,"best_ba":best}),flush=True)
    print(json.dumps({"finished":True,"best_balanced_accuracy":best}),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/raw"))
    p.add_argument("--audit",type=Path,default=Path("results/ai"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",choices=["small","resnet18","resnet18_smallstem","resnet50"],default="small")
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--size",type=int,default=128)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--steps",type=int,default=72)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--fold",type=int,choices=[0,1,2],default=0)
    p.add_argument("--seed",type=int,default=1043)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--decay",type=float,default=.01)
    p.add_argument("--smoothing",type=float,default=.05)
    p.add_argument("--sampling-power",type=float,default=1.)
    p.add_argument("--standard-weight",type=float,default=1.,
                   help="relative sampling weight for standard dataset_tag; train-fold metadata only")
    p.add_argument("--bouquet-uniform",action="store_true",
                   help="sample bouquets uniformly within each class and source without changing their total mass")
    p.add_argument("--unique-bouquet-batches",action="store_true",
                   help="draw a class/source-balanced batch without repeating any source bouquet")
    p.add_argument("--color-conditioning",action="store_true",
                   help="add a learned soft correction from five hue proportions plus neutral")
    p.add_argument("--augment",choices=["none","light","strong","strong_gray","gentle"],default="light")
    p.add_argument("--resize",choices=["pad","stretch"],default="pad")
    p.add_argument("--context",type=float,default=0.)
    p.add_argument("--bbox-jitter",type=float,default=0.,
                   help="training-only random scale/center variation of annotated boxes from full bouquets")
    p.add_argument("--variant-dir",type=Path,
                   help="optional same-image variants, sampled only in training")
    p.add_argument("--variant-probability",type=float,default=.5)
    p.add_argument("--noise-occlusion",action="store_true",
                   help="add low-level noise and small random occlusions during training")
    p.add_argument("--noise-augmentation",action="store_true",
                   help="add low-level pixel noise during training")
    p.add_argument("--occlusion-augmentation",action="store_true",
                   help="add small random rectangular occlusions during training")
    p.add_argument("--mixup",type=float,default=0.)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--init",type=Path)
    p.add_argument("--overfit",type=int,default=0)
    p.add_argument("--train-ids",type=Path,
                   help="optional newline-delimited fixed training subset; must exclude validation fold")
    p.add_argument("--save-epochs",type=int,nargs="*",default=[],
                   help="save raw model at prespecified epochs independently of validation score")
    p.add_argument("--stop-after",type=int,default=0,
                   help="stop after this many epochs while preserving the original cosine schedule")
    return p


if __name__=="__main__":
    main(parser().parse_args())
