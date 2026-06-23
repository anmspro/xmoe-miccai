"""
Reference training / evaluation loop for XMoE.

Patient-level 5-fold stratified cross-validation: every patient is assigned to exactly one
fold, slice features are pooled to a single patient-level logit, and the loss combines the
fused BCE objective with the spherical-embedding regularizers.

Smoke test (no real data needed):
    python train.py --synthetic --num_epochs 2 --batch_size 4

Real data: implement XMoEDataset in dataset.py and replace `build_dataset` below.
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from model import XMoE
from dataset import SyntheticDataset, collate


def build_dataset(args):
    if args.synthetic:
        return SyntheticDataset(n=args.n_synth, num_slices=args.num_slices,
                                img_size=args.img_size, gdim=args.gdim, cdim=args.cdim)
    # from dataset import XMoEDataset
    # return XMoEDataset(args.data_root, num_slices=args.num_slices, img_size=args.img_size)
    raise SystemExit("Provide a real dataset (see dataset.py) or pass --synthetic.")


def run_epoch(model, loader, opt, device, args, train=True):
    model.train() if train else model.eval()
    crit = nn.BCEWithLogitsLoss()
    ys, ps, tot = [], [], 0.0
    for b in loader:
        x = b["img"].to(device)
        g = b["geo"].to(device)
        c = b["clin"].to(device)
        m = b["cmask"].to(device)
        lab = b["label"].to(device)
        imask = b.get("imask")
        imask = imask.to(device) if imask is not None else None

        with torch.set_grad_enabled(train):
            out, cp, cz, *_ = model(x, g, c, m, imask=imask, ret=True)
            loss = crit(out, lab)
            if args.impute_weight > 0:                       # masked reconstruction (observed only)
                k = x.shape[1]
                c2 = c.repeat_interleave(k, dim=0)
                m2 = m.repeat_interleave(k, dim=0)
                il = ((cp - c2) ** 2 * m2).sum() / (m2.sum() + 1e-8)
                loss = loss + args.impute_weight * il
            if args.sphere_weight > 0:                       # unit-norm spherical regularizer
                sl = ((cz.norm(dim=1) - 1.0) ** 2).mean()
                loss = loss + args.sphere_weight * sl

        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()

        tot += loss.item()
        ys.extend(lab.detach().cpu().numpy())
        ps.extend((torch.sigmoid(out).detach().cpu().numpy() >= 0.5).astype(int))
    return tot / max(len(loader), 1), np.array(ys), np.array(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="run on random data (smoke test)")
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--n_synth", type=int, default=64)
    ap.add_argument("--gdim", type=int, default=4)
    ap.add_argument("--cdim", type=int, default=9)
    ap.add_argument("--num_slices", type=int, default=10)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sphere_dim", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--impute_weight", type=float, default=0.1)
    ap.add_argument("--sphere_weight", type=float, default=0.1)
    ap.add_argument("--use_tex", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = build_dataset(args)
    labels = np.array([int(ds[i]["label"]) for i in range(len(ds))])
    gdim = ds[0]["geo"].shape[0]
    cdim = ds[0]["clin"].shape[0]

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_mcc = []
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(ds)), labels)):
        tl = DataLoader(Subset(ds, tr), batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate)
        vl = DataLoader(Subset(ds, te), batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate)
        model = XMoE(gdim, cdim, sd=args.sphere_dim, temp=args.temp,
                     use_tex=args.use_tex).to(device)
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=args.lr, weight_decay=args.weight_decay)
        for _ in range(args.num_epochs):
            run_epoch(model, tl, opt, device, args, train=True)
        _, y, p = run_epoch(model, vl, opt, device, args, train=False)
        acc, f1, mcc = accuracy_score(y, p), f1_score(y, p, zero_division=0), \
            matthews_corrcoef(y, p)
        fold_mcc.append(mcc)
        print(f"[fold {fold}] acc={acc:.4f} f1={f1:.4f} mcc={mcc:.4f}")
    print(f"mean MCC over {args.n_folds} folds: {np.mean(fold_mcc):.4f}")


if __name__ == "__main__":
    main()
