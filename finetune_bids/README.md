# Fine-tuning on your own scans, with the data in BIDS

These numbered scripts run the fine-tuning of our clinical study on your own data: find the scans in a BIDS folder, build
one training label per scan from one or more raters, fine-tune stage 1 of the detector on a few labelled scans, predict,
and count found, missed and false microbleeds. They contain no data and no paths: you write your paths in `.env`.

The scripts only call the package (`cmb_valdo_base`), so install it first (see the main README). Nothing here is needed
for prediction with the released model alone: `cmb-valdo-base predict` does that for one scan.

## 1. Put your data in this layout

[BIDS](https://bids-specification.readthedocs.io) layout: raw images in `sub-*/anat/`, everything made from them (labels, brain
masks, results) below `derivatives/`. Sessions (`sub-01/ses-1/anat/`) work as well.

```
my_bids/
  sub-01/anat/sub-01_T2starw.nii.gz                                   T2*-GRE image (needed for everything)
  sub-02/anat/sub-02_T2starw.nii.gz
  derivatives/
    cmb_labels/                                                       microbleed masks (fine-tuning, training, evaluation)
      sub-01/anat/sub-01_label-CMB_desc-rater1_mask.nii.gz
      sub-01/anat/sub-01_label-CMB_desc-rater2_mask.nii.gz
    brainmask/                                                        brain masks (optional, recommended)
      sub-01/anat/sub-01_desc-brain_mask.nii.gz
    cmb-valdo-base/                                                   written by the scripts
```

What each task needs:

| task | image | microbleed mask | brain mask |
|---|---|---|---|
| prediction (`04`) | yes | no | recommended; otherwise the image must be skull-stripped (brain = voxels > 0), or set `CMB_HD_BET=1` |
| fine-tuning (`03`, `05`) | yes | yes, from every rater listed in `CMB_RATERS` | recommended |
| training from scratch (`CMB_MODE=scratch`) | yes | yes; needs many more scans than fine-tuning (the released model used 72) | recommended |
| evaluation (`06`) | yes | yes | as for prediction |

Rules for the files:
- The masks must be in the space of the image (same voxel grid). Any value above 0 counts as microbleed.
- A scan a rater read and found no microbleed in needs an **empty mask** (all 0). A missing file means "not read", and the
  scan is not used for training.
- One mask per rater, the rater in `desc-`. With several raters the scripts train on their union (a voxel counts if at least
  one rater marked it), as in our study. With one rater, list only that one.
- Images that are not called `T2starw`: set `CMB_IMAGE_SUFFIX` (for example `T2S` for VALDO-like names).

## 2. Write your settings

```bash
cp .env.example .env        # then edit .env: at least CMB_BIDS_ROOT
```

`.env` is not committed (see `.gitignore`); every value can also be given as an environment variable. The defaults are the
settings of our study: 10 scans, three draws (`CMB_DRAW_SEED` 1, 7 and 42), five folds, two network members, 30 epochs,
learning rate 1e-4, the released stage-2 classifier unchanged.

## 3. Run

```bash
python 01_check_bids.py          # finds images, labels, masks; checks shapes; writes derivatives/cmb-valdo-base/subjects.tsv
python 02_union_labels.py        # one training label per scan (union of the raters)
python 05_crossvalidate.py       # our study design: every labelled scan predicted by a model that never saw it
python 06_evaluate.py my_bids/derivatives/cmb-valdo-base/cv_finetune_n10_draw42/predictions
```

and, for a model to use on new scans:

```bash
python 03_finetune.py            # fine-tune on CMB_N_TRAIN labelled scans -> derivatives/cmb-valdo-base/models/...
CMB_MODEL=my_bids/derivatives/cmb-valdo-base/models/finetune_n10_draw42 python 04_predict.py
```

`CMB_DRY_RUN=1` prints what would be trained and predicted without doing it. Fine-tuning needs a GPU (`CMB_DEVICE=cuda`;
on an A100 about 15-20 minutes per network member); on a CPU it is too slow to be practical.

| step | question | writes |
|---|---|---|
| 01 | Which subjects are there, and which are labelled? | `subjects.tsv` |
| 02 | One training label per subject (union of the raters) | `labels/`, column `label` in `subjects.tsv` |
| 03 | Fine-tune stage 1 on N labelled scans | `models/<mode>_n<N>_draw<seed>/` (with `train.csv`) |
| 04 | Find microbleeds in every subject | `predictions/<model>/sub-*/anat/*_cmb_mask.nii.gz`, `_lesions.csv`, `_report.json` |
| 05 | Cross-validation: fine-tune per fold, predict the held-out fold | `cv_<mode>_n<N>_draw<seed>/folds.tsv`, `fold<k>/model/`, `predictions/` |
| 06 | How many microbleeds were found, missed, falsely detected? | `evaluation.tsv` in the predictions folder |

## 4. Evaluate only on scans the model did not see

The split is by **subject**, never by label: a model is never evaluated on a subject that was in its training set, even if
the evaluation uses other labels for that subject (another rater, a consensus). The images, and most of the microbleeds,
are the same, so the result would be too good. `05_crossvalidate.py` keeps this rule and checks it; to compare against
another reference (for example a consensus), evaluate the same out-of-fold predictions against that reference.

Counting (`06`, as in our study): microbleeds are 26-connected components; a labelled microbleed touched by at least one
predicted voxel is found (true positive), a predicted component touching no labelled microbleed is a false positive, an
untouched labelled microbleed is missed (false negative).

## Data protection

Do not put patient data, `.env` with real paths, or model folders fine-tuned on patient data into this repository.
Fine-tuned weights are derived from the scans they were trained on.
