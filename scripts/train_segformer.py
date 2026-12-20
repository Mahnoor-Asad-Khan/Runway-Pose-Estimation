"""Fine-tune SegFormer-B0 to find the runway. Run from the repo root.
Overfit test (do this first):
  python scripts/train_segformer.py --root data/lard_subset --train-csv data/lard_subset/labels_train.csv --overfit 50 --epochs 30
Real run:
  python scripts/train_segformer.py --root data/lard_subset --train-csv data/lard_subset/labels_train.csv --epochs 12"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from src.data.dataset import LardDataset, load_labels
from src.eval.metrics import corner_error_px
from src.geometry.corners import mask_to_corners


def loss_fn(logits, m):
    """Cross-entropy plus Dice: Dice rewards overlap, which matters when the runway is a tiny part of the image."""
    ce = F.cross_entropy(logits, m)
    p = logits.softmax(1)[:, 1]
    mf = m.float()
    dice = 1 - (2 * (p * mf).sum() + 1) / (p.sum() + mf.sum() + 1)
    return ce + dice


def predict(model, x, size, device, use_amp):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        logits = model(pixel_values=x).logits
    return F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)   # scores back at full crop size


@torch.no_grad()
def validate(model, loader, device, use_amp):
    model.eval()
    inter = union = 0
    found, total, errs = 0, 0, []
    for b in loader:
        x, m = b["image"].to(device), b["mask"].to(device)
        pred = predict(model, x, m.shape[-2:], device, use_amp).argmax(1)
        inter += ((pred == 1) & (m == 1)).sum().item()
        union += ((pred == 1) | (m == 1)).sum().item()
        for j in range(len(pred)):                     # does the Lesson 6 corner step work on the predicted mask?
            total += 1
            c = mask_to_corners(pred[j].cpu().numpy().astype(np.uint8))
            if c is not None:
                found += 1
                errs.append(corner_error_px(c, b["corners"][j].numpy()))
    return inter / max(union, 1), found / max(total, 1), (float(np.median(errs)) if errs else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--train-csv", nargs="+", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of AIRPORTS held out for validation")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs/seg_b0")
    ap.add_argument("--model", default="nvidia/mit-b0")
    ap.add_argument("--overfit", type=int, default=0, help="train and validate on the same N images (debug test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    df = load_labels(args.train_csv)
    if args.overfit:
        df = df.sample(n=args.overfit, random_state=args.seed)
        train_df = val_df = df
    else:
        airports = np.array(sorted(df["airport"].unique()))
        rng = np.random.default_rng(args.seed)
        val_air = set(rng.choice(airports, size=max(1, int(len(airports) * args.val_frac)), replace=False))
        train_df, val_df = df[~df["airport"].isin(val_air)], df[df["airport"].isin(val_air)]
        val_df = val_df.sample(n=min(len(val_df), 600), random_state=args.seed)
    print(f"train images: {len(train_df)} | validation images: {len(val_df)} (validation airports are never used for training)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if not use_amp:
        print("WARNING: no GPU found, this will be very slow")
    train_ds = LardDataset(train_df, args.root, train=not args.overfit)
    val_ds = LardDataset(val_df, args.root, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=use_amp, drop_last=len(train_ds) > args.batch_size, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            persistent_workers=args.workers > 0)

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.model, num_labels=2, id2label={0: "background", 1: "runway"}, label2id={"background": 0, "runway": 1},
        ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW([{"params": model.segformer.parameters(), "lr": args.lr},
                             {"params": model.decode_head.parameters(), "lr": args.lr * 10}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    os.makedirs(args.out, exist_ok=True)
    log, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for step, b in enumerate(train_loader):
            x, m = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=m.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss_fn(logits, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(losses[-20:]):.3f}", flush=True)
        iou, found, cerr = validate(model, val_loader, device, use_amp)
        print(f"epoch {epoch}: loss {np.mean(losses):.3f} | val IoU {iou:.3f} | corners found {found * 100:.0f}% | "
              f"median corner error {cerr:.2f} px | {time.time() - t0:.0f} s", flush=True)
        log.append(dict(epoch=epoch, loss=np.mean(losses), val_iou=iou, corners_found=found, corner_err_px=cerr))
        pd.DataFrame(log).to_csv(os.path.join(args.out, "log.csv"), index=False)
        if iou > best:
            best = iou
            model.save_pretrained(os.path.join(args.out, "best"))
    print("best validation IoU:", round(best, 3), "| saved to", os.path.join(args.out, "best"))


if __name__ == "__main__":                       # required on Windows so DataLoader workers can start
    main()