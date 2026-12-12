"""1-GPU vs 2-GPU epoch timing for the Speedup section (FA23-BCS-130). Run on Kaggle GPU T4 x2.
Times one FULL epoch over train.txt (70,700 images) on 1 GPU and on 2 GPUs (same per-GPU batch of 64),
plus a data-free GPU throughput test that shows the pure compute speedup."""
import os, random, sys, time
from pathlib import Path
import torch, torch.nn as nn, torchvision
from torchvision import transforms as T
from PIL import Image

SEED = 653403222
T0 = time.time()
PER_GPU = 64


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


FOOD = None
for r, d, f in os.walk("/kaggle/input"):
    d[:] = [x for x in d if x != "__MACOSX"]
    if "meta" in d and "images" in d and os.path.isfile(os.path.join(r, "meta", "classes.txt")):
        FOOD = r
        break
if FOOD is None:
    sys.exit("Food-101 not found")
classes = sorted(l.strip() for l in open(Path(FOOD) / "meta" / "classes.txt") if l.strip())
cidx = {c: i for i, c in enumerate(classes)}
train_ids, _, _ = split(SEED, FOOD)
items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
NG = torch.cuda.device_count()
log("GPUs available:", NG)


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(items)
    def __getitem__(self, i):
        iid, y = items[i]
        return TF(Image.open(f"{FOOD}/images/{iid}.jpg").convert("RGB")), y


TF = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.PILToTensor()])
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255


class Amp(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.m(x).float()


def make(ngpu):
    m = torchvision.models.resnet50(weights=None)
    m.fc = nn.Linear(2048, 101)
    m = m.cuda().to(memory_format=torch.channels_last)
    return nn.DataParallel(Amp(m), device_ids=list(range(ngpu))), m


def step(model, base, opt, scaler, x, y):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()


def epoch_time(ngpu):
    model, base = make(ngpu)
    opt = torch.optim.SGD(base.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda")
    dl = torch.utils.data.DataLoader(DS(), batch_size=PER_GPU * ngpu, shuffle=True, drop_last=True,
                                     num_workers=max(4, os.cpu_count() or 4), pin_memory=True, prefetch_factor=4)
    model.train(); t = time.time()
    for x, y in dl:
        x = ((x.cuda(non_blocking=True).float() - MEAN) / STD).contiguous(memory_format=torch.channels_last)
        step(model, base, opt, scaler, x, y.cuda(non_blocking=True))
    torch.cuda.synchronize()
    return (time.time() - t) / 60


def synthetic(ngpu, iters=60):
    model, base = make(ngpu)
    opt = torch.optim.SGD(base.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda")
    bs = PER_GPU * ngpu
    x = torch.randn(bs, 3, 224, 224, device="cuda").contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 101, (bs,), device="cuda")
    for _ in range(10): step(model, base, opt, scaler, x, y)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(iters): step(model, base, opt, scaler, x, y)
    torch.cuda.synchronize()
    return iters * bs / (time.time() - t)

import concurrent.futures
log("warming file cache ...")
def _read(it):
    with open(f"{FOOD}/images/{it[0]}.jpg", "rb") as fh:
        return len(fh.read())
with concurrent.futures.ThreadPoolExecutor(32) as ex:
    list(ex.map(_read, items))
log("cache warm")

res = {}
res["synthetic_img_per_s_1gpu"] = round(synthetic(1), 1)
res["synthetic_img_per_s_2gpu"] = round(synthetic(2), 1)
log("synthetic:", res)
res["epoch_min_1gpu"] = round(epoch_time(1), 2); log("1 GPU full epoch (min):", res["epoch_min_1gpu"])
res["epoch_min_2gpu"] = round(epoch_time(2), 2); log("2 GPU full epoch (min):", res["epoch_min_2gpu"])
res["epoch_speedup"] = round(res["epoch_min_1gpu"] / res["epoch_min_2gpu"], 2)
res["synthetic_speedup"] = round(res["synthetic_img_per_s_2gpu"] / res["synthetic_img_per_s_1gpu"], 2)
import json
Path("/kaggle/working/bench.json").write_text(json.dumps(res, indent=2))
log("RESULT", json.dumps(res))
