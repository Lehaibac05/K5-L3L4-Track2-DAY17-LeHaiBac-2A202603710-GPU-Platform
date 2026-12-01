"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 16
INFER_BATCH = 256
NUM_WORKERS = 8          # experiment: more workers than the 2 vCPU
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        # raw uint8 HWC 32x32 -> CHW; resize+normalize happen on the GPU (see preprocess)
        return torch.from_numpy(self.x[i]).permute(2, 0, 1), int(self.y[i])


def preprocess(x):
    """uint8 NCHW 32x32 on device -> normalized float NCHW IMAGE_SIZE."""
    x = F.interpolate(x.float().div_(255), size=IMAGE_SIZE, mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    amp = device.type == "cuda"  # fp16 tensor cores on T4; plain fp32 on --dev CPU
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(preprocess(x)), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())  # no .item() here: it would make the CPU wait for the GPU every step
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return torch.stack(losses).float().tolist()


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    return model.half() if device.type == "cuda" else model


@torch.no_grad()
def infer_step(model, x):
    x = preprocess(x)
    return model(x.half() if x.is_cuda else x)
