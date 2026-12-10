# Licence of the weight files

The code is MIT-licensed (`LICENSE`). The weight files of the releases are derived from the VALDO 2021 Task 2 data and
carry the licence of those data: **CC BY-NC-SA 4.0** (non-commercial, share alike, attribution).

| File | Trained on |
|---|---|
| `unet_seed42.pt`, `unet_seed1.pt` | all 72 T2*-GRE scans of VALDO 2021 Task 2 |
| `classifier.pt` | the 278 stage-1 candidates of 57 VALDO 2021 Task 2 scans |

Cite the data: Sudre CH et al., Where is VALDO? VAscular Lesions Detection and segmentatiOn challenge at MICCAI 2021,
Medical Image Analysis 2024; 92:103029, doi:10.1016/j.media.2023.103029; dataset doi:10.5281/zenodo.4520773.

Weights you fine-tune on your own scans are derived from these files and from your data: the share-alike terms apply, and
whether you may share them depends on your data.
