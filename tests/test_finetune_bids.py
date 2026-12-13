"""finetune_bids scripts on a tiny synthetic BIDS folder (CPU, seconds): finding files, union of raters, subject-wise folds
without overlap (dry run, no training), and the lesion-level counting of 06_evaluate.py."""
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "finetune_bids"


def _save(a, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(a.astype(np.float32 if a.dtype.kind == "f" else np.uint8), np.eye(4)), str(path))


def _run(script, env, *args):
    r = subprocess.run([sys.executable, str(SCRIPTS / script), *args], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_finetune_bids_pipeline(tmp_path):
    bids = tmp_path / "bids"
    shape = (20, 20, 10)
    for i in range(1, 7):
        s = f"sub-{i:02d}"
        _save(np.random.RandomState(i).rand(*shape), bids / s / "anat" / f"{s}_T2starw.nii.gz")
        if i <= 5:                                            # sub-06 unlabelled
            r1 = np.zeros(shape, np.uint8); r1[2:4, 2:4, 2:4] = 1; r1[10:12, 10:12, 5:7] = 1
            r2 = np.zeros(shape, np.uint8); r2[2:4, 2:4, 2:4] = 1; r2[15:17, 15:17, 1:3] = 1
            lab = bids / "derivatives" / "cmb_labels" / s / "anat"
            _save(r1, lab / f"{s}_label-CMB_desc-rater1_mask.nii.gz")
            if i <= 4:                                        # sub-05: only rater 1 -> partly labelled
                _save(r2, lab / f"{s}_label-CMB_desc-rater2_mask.nii.gz")
    env = dict(os.environ, CMB_BIDS_ROOT=str(bids), CMB_RATERS="rater1,rater2", CMB_BRAINMASK="", CMB_N_TRAIN="2",
               CMB_FOLDS="2", CMB_DRY_RUN="1", CMB_DEVICE="cpu")
    out = _run("01_check_bids.py", env)
    assert "6 images: 4 labelled, 1 partly labelled, 1 unlabelled" in out
    _run("02_union_labels.py", env)
    union = nib.load(str(bids / "derivatives/cmb-valdo-base/labels/sub-01/anat/sub-01_label-CMB_desc-union_mask.nii.gz")).get_fdata()
    assert union.sum() == 3 * 8                               # three separate microbleeds of 8 voxels each

    _run("05_crossvalidate.py", env)
    folds = (bids / "derivatives/cmb-valdo-base/cv_finetune_n2_draw42/folds.tsv").read_text().splitlines()[1:]
    assert len(folds) == 4
    for line in folds:
        subject, _, trained = line.split("\t")
        assert subject not in trained.split(";")              # never evaluated on a training subject

    pred_dir = bids / "derivatives/cmb-valdo-base/cv_finetune_n2_draw42/predictions/sub-01/anat"
    p = np.zeros(shape, np.uint8); p[3, 3, 3] = 1; p[18, 2, 8] = 1  # one microbleed found, one false positive
    _save(p, pred_dir / "sub-01_T2starw_cmb_mask.nii.gz")
    out = _run("06_evaluate.py", env, str(pred_dir.parents[1]))
    assert "TP 1, FP 1, FN 2" in out
