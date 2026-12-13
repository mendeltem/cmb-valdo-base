"""STEP 6: How good are the predictions? Lesion-level counting as in our study.

Compares each predicted mask with the training label of the subject (union of the raters, from 02_union_labels.py).
Microbleeds are 26-connected components. A labelled microbleed touched by at least one predicted voxel is found (TP); a predicted
component touching no labelled microbleed is a false positive (FP); an untouched labelled microbleed is missed (FN).
Writes <predictions folder>/evaluation.tsv (one row per subject) and prints F1, sensitivity, precision and FP per scan.
Only meaningful for subjects the model was not trained on (use the predictions of 05_crossvalidate.py).
Run: python 06_evaluate.py <predictions folder>"""
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage
import settings as S

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
pred_root = Path(sys.argv[1])
CONNECT = np.ones((3, 3, 3))
rows, total = [], np.zeros(3, int)
for r in S.read_subjects():
    if not r.get("label"):
        continue
    pred_file = S.anat_dir(pred_root, Path(r["image"])) / Path(r["image"]).name.replace(".nii.gz", "_cmb_mask.nii.gz")
    if not pred_file.exists():
        continue
    ref, n_ref = ndimage.label(np.asarray(nib.load(r["label"]).dataobj) > 0, CONNECT)
    pred, n_pred = ndimage.label(np.asarray(nib.load(str(pred_file)).dataobj) > 0, CONNECT)
    tp = len(set(np.unique(ref[pred > 0])) - {0})
    fp = sum(1 for i in range(1, n_pred + 1) if not ref[pred == i].any())
    fn = n_ref - tp
    total += (tp, fp, fn)
    rows.append(f"{r['subject']}\t{n_ref}\t{n_pred}\t{tp}\t{fp}\t{fn}")
if not rows:
    raise SystemExit(f"STOP: no prediction for a labelled subject in {pred_root}")
(pred_root / "evaluation.tsv").write_text("subject\tlabelled\tpredicted\tTP\tFP\tFN\n" + "\n".join(rows) + "\n")
tp, fp, fn = total
sens, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
f1 = 2 * tp / max(2 * tp + fp + fn, 1)
print(f"-> {len(rows)} subjects: TP {tp}, FP {fp}, FN {fn}; F1 {f1:.2f}, sensitivity {sens:.2f}, precision {prec:.2f}, "
      f"FP per scan {fp / len(rows):.1f}. Written: {pred_root / 'evaluation.tsv'}")
