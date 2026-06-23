# XMoE — Spherical Clinical Embedding with Adaptive Multi-Expert Fusion

Implementation of **XMoE**, a missingness-aware multimodal Mixture-of-Experts for
abdominal aortic aneurysm (AAA) rupture classification, from our MICCAI 2026 paper
*"Spherical Clinical Embedding with Adaptive Multi-Expert Fusion for AAA Rupture
Classification."*

This repository releases the **core method only** (model + reference training loop). The
private AAA cohort and trained weights are not included.

## Method

XMoE fuses four experts through a confidence-driven adaptive router:

| Expert | Input | Module |
|---|---|---|
| Deep semantic | mask-modulated CT/MRI slices | ConvNeXt-Tiny backbone |
| Geometric | geometry / radiomics descriptors | MLP |
| Clinical | tabular variables + missingness mask | spherical tabular embedding + MLP |
| Unified | image features + clinical values + mask | cross-modal MLP |

The clinical expert encodes values **and** their missingness mask into a unit-norm
(spherical) latent and reconstructs missing entries, so missingness is modeled as a
structured signal rather than noise. The router converts per-expert confidences into
temperature-scaled softmax weights; the fused logit is mean-pooled over slices to a single
**patient-level** prediction.

## Install

```bash
pip install -r requirements.txt
```

## Quick start (no data needed)

Smoke-test the full model and training loop on random tensors:

```bash
python train.py --synthetic --num_epochs 2 --batch_size 4 --img_size 64
```

## Train on your own data

1. Implement `XMoEDataset` in [`dataset.py`](dataset.py). Each item is one patient and must
   return `img (K,1,H,W)`, `geo (gdim,)`, `clin (cdim,)`, `cmask (cdim,)`, `label`, `pid`,
   and optionally a segmentation `imask (K,1,H,W)` for mask-guided pooling.
2. Point `build_dataset` in [`train.py`](train.py) at your dataset and run:

```bash
python train.py --data_root /path/to/data --num_slices 10 --batch_size 4
```

Evaluation uses patient-level 5-fold stratified cross-validation (each patient in exactly
one fold). The clinical missingness mask uses `1.0 = observed`, `0.0 = missing`.

## Default hyperparameters

| | value |
|---|---|
| optimizer | AdamW, lr `1e-4`, weight decay `1e-4` |
| slices per patient | 10 |
| router temperature `τ` | 0.5 |
| sphere dimension | 64 |
| imputation / sphere loss weights | 0.1 / 0.1 |

Loss = fused `BCEWithLogits` + `0.1 ·` masked imputation MSE (observed entries) +
`0.1 ·` spherical unit-norm regularizer.

## Data

- **AAA** — private single-center cohort, collected under IRB approval with a waiver of
  informed consent. Not released.
- **OASIS-1** — public, available at <https://www.oasis-brains.org/>.

## Citation

```bibtex
@inproceedings{xmoe,
  title     = {Spherical Clinical Embedding with Adaptive Multi-Expert Fusion for AAA Rupture Classification},
  author    = {Roby, Merjulah and Sakib, Abu Noman Md and Zhang, Zijie and Muluk, Satish C. and Eskandari, Mark K. and Kashyap, Vikram S. and Finol, Ender A.},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2026}
}
```

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
