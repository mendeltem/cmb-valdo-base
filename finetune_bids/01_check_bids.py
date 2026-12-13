"""STEP 1: Which subjects are in the BIDS folder, and which of them have microbleed labels?

For every T2*-GRE image (sub-*/anat/*_<CMB_IMAGE_SUFFIX>.nii.gz, also with sessions) it looks for
  - the label of every rater in CMB_RATERS: derivatives/<CMB_LABELS>/sub-*/anat/sub-*_label-CMB_desc-<rater>_mask.nii.gz
  - the brain mask (optional):            derivatives/<CMB_BRAINMASK>/sub-*/anat/sub-*_desc-brain_mask.nii.gz
and checks that every label and mask has the shape of the image. A subject is "labelled" only if every rater has a label
file (a scan without microbleeds needs an empty mask, otherwise it would count as not read).
Writes <CMB_OUT>/subjects.tsv (one row per image) and prints a summary. Run: python 01_check_bids.py"""
import sys
import nibabel as nib
import numpy as np
from scipy import ndimage
import settings as S

images = sorted(list(S.BIDS.glob(f"sub-*/anat/*_{S.IMAGE_SUFFIX}.nii.gz")) + list(S.BIDS.glob(f"sub-*/ses-*/anat/*_{S.IMAGE_SUFFIX}.nii.gz")))
if not images:
    raise SystemExit(f"STOP: no image matching sub-*/[ses-*/]anat/*_{S.IMAGE_SUFFIX}.nii.gz in {S.BIDS}")

rows, problems = [], []
for image in images:
    name = S.entities(image)
    shape = nib.load(str(image)).shape[:3]
    raters = S.RATERS or [None]
    labels = []
    for rater in raters:
        desc = f"_desc-{rater}" if rater else ""
        labels.append(S.anat_dir(S.BIDS / "derivatives" / S.LABELS, image) / f"{name}_label-CMB{desc}_mask.nii.gz")
    found = [p for p in labels if p.exists()]
    mask = S.anat_dir(S.BIDS / "derivatives" / S.BRAINMASK, image) / f"{name}_desc-brain_mask.nii.gz" if S.BRAINMASK else None
    if mask is not None and not mask.exists():
        problems.append(f"{name}: no brain mask ({mask.name}); the image is used as skull-stripped (voxels > 0)")
        mask = None
    n_cmb = []
    for p in found + ([mask] if mask else []):
        if nib.load(str(p)).shape[:3] != shape:
            problems.append(f"{name}: {p.name} has shape {nib.load(str(p)).shape[:3]}, the image {shape}")
    for p in found:
        n_cmb.append(int(ndimage.label(np.asarray(nib.load(str(p)).dataobj) > 0, np.ones((3, 3, 3)))[1]))
    status = "labelled" if len(found) == len(labels) else ("partly labelled" if found else "unlabelled")
    if status == "partly labelled":
        problems.append(f"{name}: labels of only {len(found)} of {len(labels)} raters; not used for training")
    rows.append(dict(subject=name, image=str(image), status=status, labels=";".join(str(p) for p in found),
                     mask=str(mask) if mask else "", cmb_per_rater=";".join(map(str, n_cmb))))

S.OUT.mkdir(parents=True, exist_ok=True)
head = list(rows[0])
S.SUBJECTS_TSV.write_text("\n".join(["\t".join(head)] + ["\t".join(r[k] for k in head) for r in rows]) + "\n")
for p in problems:
    print("NOTE ", p)
count = {s: sum(r["status"] == s for r in rows) for s in ("labelled", "partly labelled", "unlabelled")}
print(f"-> {len(rows)} images: {count['labelled']} labelled, {count['partly labelled']} partly labelled, {count['unlabelled']} unlabelled "
      f"(raters: {', '.join(S.RATERS) or 'one, no desc'}). Written: {S.SUBJECTS_TSV}")
sys.exit(1 if any("has shape" in p for p in problems) else 0)
