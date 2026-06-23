"""
XMoE: Spherical Clinical Embedding with Adaptive Multi-Expert Fusion
for AAA Rupture Classification (MICCAI 2026).

Self-contained reference implementation of the core method. The model fuses four
experts through a confidence-driven adaptive router:

  * Deep semantic expert  - ConvNeXt-Tiny over mask-modulated CT/MRI slices.
  * Geometric expert      - MLP over handcrafted geometry / radiomics descriptors.
  * Clinical expert       - missingness-aware spherical tabular embedding + MLP.
  * Unified expert        - cross-modal MLP over image features + clinical values + mask.

The router builds a confidence descriptor from per-expert sigmoid logits and produces
temperature-scaled softmax weights; the fused logit is mean-pooled over slices to a single
patient-level prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SphericalTabularImputer(nn.Module):
    """Jointly encodes clinical values and their missingness mask, returns an imputed
    feature estimate and a unit-norm (spherical) latent embedding."""

    def __init__(self, num_features, sphere_dim=64, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(num_features * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, sphere_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(sphere_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_features),
        )

    def forward(self, features, missing_mask):
        x = torch.cat([features, missing_mask], dim=1)
        z = self.encoder(x)
        z_norm = z / (z.norm(dim=1, keepdim=True) + 1e-8)
        pred = self.decoder(z_norm)
        return pred, z_norm


class CTBackbone(nn.Module):
    """ConvNeXt-Tiny adapted to single-channel input, with optional mask-guided pooling."""

    def __init__(self, freeze=True):
        super().__init__()
        m = torchvision.models.convnext_tiny(
            weights=torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT)
        old = m.features[0][0]
        nw = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                       stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            nw.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        m.features[0][0] = nw
        self.bb = m.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 768
        if freeze:
            for p in self.bb.parameters():
                p.requires_grad = False
            for p in self.bb[-2:].parameters():
                p.requires_grad = True
            for p in self.bb[0][0].parameters():
                p.requires_grad = True

    def forward(self, x, m=None):
        z = self.bb(x)
        if m is not None:
            mm = F.interpolate(m, size=(z.shape[2], z.shape[3]), mode="nearest")
            if float(mm.sum(dim=(2, 3), keepdim=True).max().detach().cpu().item()) < 1e-6:
                z = self.pool(z).flatten(1)
            else:
                s = (z * mm).sum(dim=(2, 3))
                d = mm.sum(dim=(2, 3)).clamp_min(1e-6)
                z = s / d
        else:
            z = self.pool(z).flatten(1)
        return z


class Geo(nn.Module):
    """Geometric / radiomics descriptor expert."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        if d > 0:
            self.net = nn.Sequential(
                nn.Linear(d, 128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, g):
        if self.d == 0:
            return torch.zeros((g.shape[0],), device=g.device, dtype=g.dtype)
        return self.net(g).squeeze(1)


class Clin(nn.Module):
    """Clinical expert with missingness-aware spherical embedding."""

    def __init__(self, d, sd=64):
        super().__init__()
        self.imp = SphericalTabularImputer(num_features=d, sphere_dim=sd)
        self.net = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, t, m):
        p, z = self.imp(t, m)
        x = m * t + (1 - m) * p          # keep observed entries, fill missing with estimate
        y = self.net(x).squeeze(1)
        return y, p, z


class Tex(nn.Module):
    """Optional lightweight texture branch over the (masked) slice."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.AdaptiveAvgPool2d(1),
        )
        self.h = nn.Linear(128, 1)

    def forward(self, x, m=None):
        z = self.f(x)
        if m is not None:
            mm = F.interpolate(m, size=(z.shape[2], z.shape[3]), mode="nearest")
            if float(mm.sum(dim=(2, 3), keepdim=True).max().detach().cpu().item()) < 1e-6:
                z = z.mean(dim=(2, 3))
            else:
                s = (z * mm).sum(dim=(2, 3))
                d = mm.sum(dim=(2, 3)).clamp_min(1e-6)
                z = s / d
        else:
            z = z.mean(dim=(2, 3))
        return self.h(z).squeeze(1)


class Unified(nn.Module):
    """Cross-modal expert over CT features, clinical values, and missingness mask."""

    def __init__(self, cdim, fdim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fdim + cdim * 2, 256), nn.ReLU(True), nn.Dropout(0.2),
            nn.Linear(256, 1))

    def forward(self, f, c, m):
        return self.net(torch.cat([f, c, m], dim=1)).squeeze(1)


class Router(nn.Module):
    """Maps a confidence descriptor to per-expert routing logits."""

    def __init__(self, d, n_experts=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(True), nn.Dropout(0.15),
            nn.Linear(64, 64), nn.ReLU(True), nn.Linear(64, n_experts))

    def forward(self, r):
        return self.net(r)


class XMoE(nn.Module):
    """Four-expert adaptive mixture for AAA rupture classification.

    Forward inputs:
        x     : (B, K, 1, H, W) stack of K slices per patient.
        g     : (B, gdim)       geometric / radiomics descriptor (gdim may be 0).
        c     : (B, cdim)       clinical feature vector.
        cm    : (B, cdim)       binary missingness mask (1 = observed, 0 = missing).
        imask : (B, K, 1, H, W) optional segmentation mask for mask-guided pooling.
        ab    : optional set/str of experts to ablate, subset of {"ct","geo","clin","uni"}.
        ret   : if True, also return (imputed, sphere_emb, weights, expert_logits, slice_logits).

    Returns the patient-level fused logit (B,), suitable for BCEWithLogitsLoss.
    """

    def __init__(self, gdim, cdim, sd=64, freeze=True, temp=0.5, use_tex=False):
        super().__init__()
        self.ctbb = CTBackbone(freeze=freeze)
        self.cth = nn.Linear(768, 1)
        self.tex = Tex() if use_tex else None
        self.ctf = nn.Linear(2, 1) if use_tex else None
        self.geo = Geo(gdim)
        self.clin = Clin(cdim, sd=sd)
        self.uni = Unified(cdim, fdim=768)
        self.rou = Router(6, n_experts=4)
        self.temp = temp
        self.use_tex = use_tex

    def forward(self, x, g, c, cm, imask=None, ab=None, ret=False):
        b, k = x.shape[0], x.shape[1]
        x2 = x.view(b * k, *x.shape[2:])
        im2 = imask.view(b * k, *imask.shape[2:]) if imask is not None else None
        g2 = g.repeat_interleave(k, dim=0)
        c2 = c.repeat_interleave(k, dim=0)
        cm2 = cm.repeat_interleave(k, dim=0)

        feat = self.ctbb(x2, im2)
        ld = self.cth(feat).squeeze(1)
        if self.use_tex and self.tex is not None:
            lt = self.tex(x2, im2)
            ld = self.ctf(torch.stack([ld, lt], dim=1)).squeeze(1)
        lg = self.geo(g2)
        lc, cp, cz = self.clin(c2, cm2)
        lu = self.uni(feat, c2, cm2)

        if ab:
            if "ct" in ab: ld = ld * 0
            if "geo" in ab: lg = lg * 0
            if "clin" in ab: lc = lc * 0
            if "uni" in ab: lu = lu * 0

        pd, pg, pc, pu = (torch.sigmoid(v) for v in (ld, lg, lc, lu))
        stab = torch.abs(pd - 0.5)
        marg = torch.abs(torch.sigmoid((ld + lg + lc + lu) / 4.0) - 0.5)
        r = torch.stack([stab, pd, pg, pc, pu, marg], dim=1)
        w = torch.softmax(self.rou(r) / self.temp, dim=1)

        if ab:
            mk = torch.ones_like(w)
            for j, name in enumerate(["ct", "geo", "clin", "uni"]):
                if name in ab:
                    mk[:, j] = 0
            w = w * mk
            w = w / (w.sum(dim=1, keepdim=True) + 1e-8)

        pe = torch.stack([ld, lg, lc, lu], dim=1)
        fs = (w * pe).sum(dim=1).view(b, k)
        att = torch.softmax(fs, dim=1)
        f = (att * fs).sum(dim=1)                 # patient-level pooled logit
        if ret:
            return f, cp, cz, w, pe, fs
        return f
