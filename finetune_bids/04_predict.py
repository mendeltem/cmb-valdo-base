"""STEP 4: Find microbleeds in every subject of the BIDS folder.

Uses the model in CMB_MODEL (a folder from 03_finetune.py), or the released public model if CMB_MODEL is empty.
Labels are not needed. Output per subject, in the space of the image:
  <CMB_OUT>/predictions/<model name>/sub-*/anat/sub-*_<suffix>_cmb_mask.nii.gz, _lesions.csv, _report.json
Run: python 04_predict.py [--force]    (after 01_check_bids.py; --force redoes subjects that already have a result)"""
import sys
from pathlib import Path
import settings as S

model = Path(S.MODEL) if S.MODEL else None
out_root = S.OUT / "predictions" / (model.name if model else "released")
rows = S.read_subjects()
print(f"-> predicting {len(rows)} subjects with {'model ' + str(model) if model else 'the released model'} -> {out_root}")
S.predict(rows, model, out_root, force="--force" in sys.argv)
print("-> done" + (" (dry run)" if S.DRY_RUN else ""))
