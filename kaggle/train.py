"""Food-101 training / retraining script (FA23-BCS-130) -- runs on Kaggle, GPU T4 x2.

First run  (no model.pt in the checkpoint dataset): ImageNet ResNet-50, all of train.txt, FIRST_EPOCHS epochs.
Later runs (model.pt present)                     : load model.pt, RETRAIN_EPOCHS epochs on the new batch
                                                    + RETRAIN_EXTRA random images from train.txt.
Always: evaluate top-1 on the full test.txt, write /kaggle/working/model.pt and metrics.json.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T
from PIL import Image

STUDENT_ID = "FA23-BCS-130"
SEED = 653403222
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
FIRST_EPOCHS = 18
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
BATCH = 128            # total batch (64 per GPU)
FIRST_LR = 0.02
RETRAIN_LR = 0.003
OUT = Path("/kaggle/working")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# ---------------------------------------------------------------- split (same logic as split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):  # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)  # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---------------------------------------------------------------- locate inputs
def find_food101():
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]      # skip Mac junk folder
        if "meta" in dirs and "images" in dirs and os.path.isfile(os.path.join(root, "meta", "classes.txt")):
            return root
    return None


def find_file(name):
    hits = []
    for root, dirs, files in os.walk("/kaggle/input"):
                dirs[:] = [d for d in dirs if d not in ("images", "__MACOSX")]   # never walk the 101k images or Mac junk
        if name in files:
            hits.append(os.path.join(root, name))
    return hits


log("torch", torch.__version__, "| torchvision", torchvision.__version__)
log("/kaggle/input top level:", os.listdir("/kaggle/input"))
NGPU = torch.cuda.device_count()
log("GPU count:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)])
if NGPU < 2:
    sys.exit("ERROR: need 2 GPUs (T4 x2) but found %d. Push with --accelerator NvidiaTeslaT4." % NGPU)

FOOD = find_food101()
if FOOD is None:
    sys.exit("ERROR: Food-101 dataset (folder with meta/ and images/) not found under /kaggle/input")
log("Food-101 root:", FOOD)

classes = sorted(l.strip() for l in open(Path(FOOD) / "meta" / "classes.txt") if l.strip())
assert len(classes) == 101, len(classes)
cidx = {c: i for i, c in enumerate(classes)}
train_ids, test_ids, _reserved = split(SEED, FOOD, TRAIN_FRAC, TEST_FRAC)   # reserved 10% is never touched
log(f"split: train={len(train_ids)} test={len(test_ids)}")
assert len(train_ids) == 70700 and len(test_ids) == 20200, "split sizes are not 70700/20200"

ckpt_hits = find_file("model.pt")
batch_hits = find_file("batch.csv")
name_hits = find_file("batch_name.txt")
run_hits = find_file("run_id.txt")
RUN_ID = Path(run_hits[0]).read_text().strip() if run_hits else "manual"
BATCH_NAME = Path(name_hits[0]).read_text().strip() if name_hits else "none"
log("model.pt found:", ckpt_hits, "| batch.csv:", batch_hits, "| batch_name:", BATCH_NAME, "| run_id:", RUN_ID)

batch_rows = []
if batch_hits:
    for line in open(batch_hits[0]).read().splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        iid, label = [p.strip() for p in line.split(",")[:2]]
        if label not in cidx:
            log("skip row with unknown label:", line)
            continue
        if not os.path.exists(f"{FOOD}/images/{iid}.jpg"):
            log("skip row, image missing:", line)
            continue
        batch_rows.append((iid, cidx[label]))
log("batch rows usable:", len(batch_rows))

FIRST_RUN = not ckpt_hits
if FIRST_RUN and batch_rows:
    sys.exit("ERROR: a batch was supplied but no model.pt checkpoint was found - refusing to train from scratch.")


# ---------------------------------------------------------------- data
class DS(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        img = Image.open(f"{FOOD}/images/{iid}.jpg").convert("RGB")
        return self.tf(img), y


train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.PILToTensor()])
eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.PILToTensor()])
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255
NW = max(4, os.cpu_count() or 4)


def prep(x):
    x = x.cuda(non_blocking=True).float()
    x = (x - MEAN) / STD
    return x.contiguous(memory_format=torch.channels_last)


def loader(items, tf, train):
    return torch.utils.data.DataLoader(
        DS(items, tf), batch_size=BATCH, shuffle=train, drop_last=train, num_workers=NW,
        pin_memory=True, persistent_workers=True, prefetch_factor=4)


# ---------------------------------------------------------------- model
class Amp(nn.Module):
    """autocast inside forward so it also works in DataParallel replicas"""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.m(x).float()


base = torchvision.models.resnet50(
    weights=None if not FIRST_RUN else torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
base.fc = nn.Linear(base.fc.in_features, len(classes))
if not FIRST_RUN:
    state = torch.load(ckpt_hits[0], map_location="cpu")
    assert state["classes"] == classes, "class order in checkpoint differs"
    base.load_state_dict(state["state_dict"])
    log("loaded checkpoint", ckpt_hits[0])
base = base.cuda().to(memory_format=torch.channels_last)
model = nn.DataParallel(Amp(base), device_ids=list(range(NGPU)))

if FIRST_RUN:
    items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
    epochs, lr, smooth = FIRST_EPOCHS, FIRST_LR, 0.1
else:
    extra = random.Random(int(time.time())).sample(train_ids, RETRAIN_EXTRA)
    items = batch_rows + [(i, cidx[i.split("/")[0]]) for i in extra]
    epochs, lr, smooth = RETRAIN_EPOCHS, RETRAIN_LR, 0.0
log(f"mode={'FIRST RUN' if FIRST_RUN else 'RETRAIN'} images={len(items)} epochs={epochs} lr={lr}")

tl = loader(items, train_tf, True)
opt = torch.optim.SGD(base.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
steps = epochs * len(tl)
if FIRST_RUN:
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
else:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
crit = nn.CrossEntropyLoss(label_smoothing=smooth)
scaler = torch.amp.GradScaler("cuda")

# ---------------------------------------------------------------- train
t_train = time.time()
for ep in range(epochs):
    model.train()
    t_ep, tot, n = time.time(), 0.0, 0
    for x, y in tl:
        x, y = prep(x), y.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item() * y.size(0)
        n += y.size(0)
    log(f"epoch {ep + 1}/{epochs} loss={tot / n:.4f} epoch_time={(time.time() - t_ep) / 60:.2f} min")
train_minutes = (time.time() - t_train) / 60
log(f"training finished in {train_minutes:.1f} min on {NGPU} GPUs")

# ---------------------------------------------------------------- evaluate on test.txt
model.eval()
test_items = [(i, cidx[i.split("/")[0]]) for i in test_ids]
correct = total = 0
with torch.no_grad():
    for x, y in loader(test_items, eval_tf, False):
        pred = model(prep(x)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.size(0)
acc = correct / total
log(f"TEST top-1 accuracy = {acc:.4f} ({correct}/{total})")

# ---------------------------------------------------------------- write outputs
torch.save({"state_dict": {k: v.cpu() for k, v in base.state_dict().items()}, "classes": classes}, OUT / "model.pt")

if FIRST_RUN:
    metrics = dict(accuracy=round(acc, 4), model_version="build-0", trained_on_batch="none",
                   gpus=NGPU, train_minutes=round(train_minutes, 1), student_id=STUDENT_ID)
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
else:
    prev_hits = [p for p in find_file("metrics.json") if os.path.dirname(p) == os.path.dirname(ckpt_hits[0])]
    prev = json.load(open(prev_hits[0])) if prev_hits else {}
    metrics = dict(accuracy=round(acc, 4), model_version="pending", trained_on_batch=BATCH_NAME,
                   gpus=int(prev.get("gpus", NGPU)), train_minutes=float(prev.get("train_minutes", round(train_minutes, 1))),
                   student_id=STUDENT_ID)
metrics["run_id"] = RUN_ID
metrics["retrain_minutes"] = None if FIRST_RUN else round(train_minutes, 1)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
log("metrics:", json.dumps(metrics))
log(f"TOTAL script time {(time.time() - T0) / 60:.1f} min")
