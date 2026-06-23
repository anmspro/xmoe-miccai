"""
Dataset interface for XMoE.

The model is data-agnostic: it only needs, per patient, a stack of K slices plus
geometric, clinical, and missingness vectors. Implement ``XMoEDataset`` for your own
cohort, or use ``SyntheticDataset`` to smoke-test the pipeline without any real data.

Each __getitem__ must return a dict with:
    img    : FloatTensor (K, 1, H, W)   - K slices for the patient (single channel).
    geo    : FloatTensor (gdim,)        - geometric / radiomics descriptor (gdim may be 0).
    clin   : FloatTensor (cdim,)        - clinical feature vector (standardized).
    cmask  : FloatTensor (cdim,)        - missingness mask, 1.0 = observed, 0.0 = missing.
    label  : FloatTensor scalar         - binary label (0/1).
    pid    : str/int                    - patient id (used to keep folds patient-disjoint).
    imask  : FloatTensor (K, 1, H, W)   - OPTIONAL segmentation mask for mask-guided pooling.

Note: the private AAA cohort used in the paper is not released (collected under IRB with a
waiver of informed consent). The public OASIS-1 dataset can be obtained from
https://www.oasis-brains.org/ .
"""

import torch
from torch.utils.data import Dataset


class XMoEDataset(Dataset):
    """Template — fill in loading for your own data."""

    def __init__(self, root, num_slices=10, img_size=224):
        super().__init__()
        self.root = root
        self.num_slices = num_slices
        self.img_size = img_size
        # Populate self.samples (one entry per patient) from `root`.
        self.samples = []
        raise NotImplementedError(
            "Implement loading for your cohort, or use SyntheticDataset for a smoke test.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        raise NotImplementedError


class SyntheticDataset(Dataset):
    """Random tensors with the correct shapes — lets you verify the model/training loop
    run end-to-end without any real data."""

    def __init__(self, n=64, num_slices=10, img_size=64, gdim=4, cdim=9,
                 missing_rate=0.1, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, num_slices, 1, img_size, img_size, generator=g)
        self.geo = torch.randn(n, gdim, generator=g)
        self.clin = torch.randn(n, cdim, generator=g)
        self.cmask = (torch.rand(n, cdim, generator=g) > missing_rate).float()
        self.clin = self.clin * self.cmask          # zero-impute the "missing" entries
        self.label = (torch.rand(n, generator=g) > 0.5).float()
        self.pid = [f"P{i:04d}" for i in range(n)]
        self.gdim, self.cdim = gdim, cdim

    def __len__(self):
        return len(self.label)

    def __getitem__(self, i):
        return {
            "img": self.x[i], "geo": self.geo[i], "clin": self.clin[i],
            "cmask": self.cmask[i], "label": self.label[i], "pid": self.pid[i],
        }


def collate(batch):
    """Stack a list of sample dicts into a batched dict; passes `imask` through if present."""
    out = {
        "img": torch.stack([b["img"] for b in batch]),
        "geo": torch.stack([b["geo"] for b in batch]),
        "clin": torch.stack([b["clin"] for b in batch]),
        "cmask": torch.stack([b["cmask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "pid": [b["pid"] for b in batch],
    }
    if "imask" in batch[0]:
        out["imask"] = torch.stack([b["imask"] for b in batch])
    return out
