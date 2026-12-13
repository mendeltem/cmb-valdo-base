"""STEP 2: One training label per subject: the union of the raters' labels (as in our study).

A voxel is a microbleed if at least one rater marked it. With one rater the label is used as it is.
Writes <CMB_OUT>/labels/sub-*/anat/sub-*_label-CMB_desc-union_mask.nii.gz and the column "label" into subjects.tsv.
Run: python 02_union_labels.py   (after 01_check_bids.py)"""
from pathlib import Path
import nibabel as nib
import numpy as np
import settings as S

rows = S.read_subjects()
for r in rows:
    r["label"] = ""
    if r["status"] != "labelled":
        continue
    files = r["labels"].split(";")
    if len(files) == 1:
        r["label"] = files[0]
        continue
    first = nib.load(files[0])
    union = np.zeros(first.shape[:3], bool)
    for f in files:
        union |= np.asarray(nib.load(f).dataobj) > 0
    out = S.anat_dir(S.OUT / "labels", Path(r["image"])) / f"{r['subject']}_label-CMB_desc-union_mask.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(union.astype(np.uint8), first.affine, first.header), str(out))
    r["label"] = str(out)

S.write_subjects(rows)
print(f"-> training label for {sum(bool(r['label']) for r in rows)} subjects "
      f"({'union of ' + ', '.join(S.RATERS) if len(S.RATERS) > 1 else 'one rater'}). Updated: {S.SUBJECTS_TSV}")
