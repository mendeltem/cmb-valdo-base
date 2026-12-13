# cmb-valdo-base

Finds cerebral microbleeds (CMB) on T2*-weighted gradient-echo MRI, and lets you adapt the model to your own scanner with a
few labelled scans. The model was trained on the public [VALDO 2021](https://doi.org/10.5281/zenodo.4520773) data only
(Task 2, 72 scans) and is the public starting model of our clinical study (manuscript in submission).

Two stages:
1. a 3D U-Net marks every voxel that looks like a microbleed (two networks, averaged);
2. a small 3D CNN looks at each candidate again and keeps or rejects it.

Fine-tuning changes stage 1 only; stage 2 stays the released classifier. In our clinic, fine-tuning on ten labelled scans
was enough: more scans helped little.

## Install

```bash
conda create -n cmb python=3.11 -y && conda activate cmb
pip install torch --index-url https://download.pytorch.org/whl/cpu        # or the CUDA build for your GPU
pip install git+https://github.com/mendeltem/cmb-valdo-base.git
cmb-valdo-base selftest                                                   # synthetic run, no download, about 1 min
```

Recommended, as in training: [FSL](https://fsl.fmrib.ox.ac.uk) for the bias-field correction (`fast`) and
[HD-BET](https://github.com/MIC-DKFZ/HD-BET) for the brain mask. Without FSL, `pip install SimpleITK` gives N4 instead.
The weights (about 180 MB) are downloaded on first use and checked by SHA-256.

## Predict

```bash
cmb-valdo-base predict -i sub-01_T2star.nii.gz -o out/ --mask sub-01_brain_mask.nii.gz
cmb-valdo-base predict -i sub-01_T2star.nii.gz -o out/ --hd-bet                  # brain mask by HD-BET
cmb-valdo-base predict -i sub-01_T2star.nii.gz -o out/ --model-dir my_model/     # your fine-tuned model
```

Without `--mask` or `--hd-bet` the image is assumed to be skull-stripped (brain = voxels > 0).
Outputs in `out/`, in the space and orientation of the input:

| file | content |
|---|---|
| `<name>_cmb_mask.nii.gz` | the microbleeds (1) |
| `<name>_lesions.csv` / `.json` | one row per candidate: volume (mm³), centre (mm), stage-1 probability, classifier score, kept or not |
| `<name>_report.json` | settings, preprocessing, versions, timings |

About 4 minutes per scan on 8 CPU threads (half of it FSL), seconds on a GPU (`--device cuda`).

## Fine-tune on your scans

Write a CSV with one row per labelled scan (label: microbleed mask in the space of the image, any value > 0; scans without
microbleeds are allowed; `mask` is optional):

```
image,label,mask
scans/sub-01_T2star.nii.gz,labels/sub-01_cmb.nii.gz,masks/sub-01_brain.nii.gz
scans/sub-02_T2star.nii.gz,labels/sub-02_cmb.nii.gz,masks/sub-02_brain.nii.gz
```

```bash
cmb-valdo-base finetune --list train.csv -o my_model/ --device cuda      # 30 epochs, learning rate 1e-4
cmb-valdo-base predict  -i new_scan.nii.gz -o out/ --model-dir my_model/
```

Data in BIDS, several raters, or the cross-validation of our study (fine-tune per fold, predict the held-out scans, count found,
missed and false microbleeds): see [`finetune_bids/`](finetune_bids/README.md).

`train` instead of `finetune` starts from random weights (60 epochs, learning rate 3e-4; needs many more scans).
On an A100 GPU one epoch takes about half a minute (30 epochs: about 15-20 minutes per network); on a CPU training is too slow to be practical. `--seeds 42` trains one network
instead of two (half the time). Evaluate a fine-tuned model only on scans it was not trained on.

## Exactly repeatable

- Prediction: the same scan, weights and versions give bit-identical masks, probabilities and tables.
- Training: the same scans, seed, versions and hardware give bit-identical weights (deterministic cuDNN/cuBLAS kernels,
  fixed seeds for the network and the window sampling). Different GPU models round differently in the last bits, so
  repeat on the same GPU model. Every model folder records Python, PyTorch, CUDA,
  cuDNN, GPU and threads in `model.json`.
- Checks: `pytest` (CPU), `python tools/repeat_check.py ...` (on your GPU, with public scans).

## How the released weights were made

| file | what |
|---|---|
| `unet_seed42.pt`, `unet_seed1.pt` | stage 1, anisotropic 3D U-Net (22.5 M parameters; inputs: inverted T2* and its fast radial symmetry transform on a 0.5 × 0.5 × 1 mm grid), trained on all 72 VALDO Task 2 scans (236 microbleeds), 60 epochs, seeds 42 and 1 |
| `classifier.pt` | stage 2, 3D CNN on a 16 mm cube around each candidate (components of stage-1 probability > 0.15, at least 1 mm³); trained on the 278 candidates of 57 VALDO scans; 3 networks; threshold 0.45 from five-fold out-of-fold F1 |

The design was chosen on VALDO before any clinical scan was used. The classifier file is the one of the published
analysis: on the study's own candidates it reproduces the stored decisions exactly. Research code:
[cmb-valdo-chain](https://github.com/mendeltem/cmb-valdo-chain).

## Licence and citation

Code: MIT (`LICENSE`). Weights: CC BY-NC-SA 4.0, as the VALDO data (`WEIGHTS-LICENSE.md`). Research software, not a medical device.
Please cite the VALDO data: Sudre CH et al., Where is VALDO? VAscular Lesions Detection and segmentatiOn challenge at
MICCAI 2021. Medical Image Analysis 2024; 92:103029. doi:10.1016/j.media.2023.103029
