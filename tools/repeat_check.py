"""Exact-repetition check on real data (use public scans): fine-tune twice with the same seed and predict twice;
both must be bit-identical. Prints the environment, because bit-identity holds only on the same GPU model and versions.

    python tools/repeat_check.py --list train.csv --scan test.nii.gz --out runs/repeat --device cuda [--weights-dir DIR]
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cmb_valdo_base import train as T          # noqa: E402
from cmb_valdo_base.cli import predict         # noqa: E402
from cmb_valdo_base.weights import released    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True); ap.add_argument("--scan", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--weights-dir"); ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--windows", type=int, default=40)
a = ap.parse_args()
base = released(a.weights_dir)["unet"]
states = []
for k in range(2):
    info = T.run(a.list, f"{a.out}/ft{k}", "finetune", base, seeds=(42,), epochs=a.epochs, device=a.device, n_windows=a.windows)
    states.append(torch.load(f"{a.out}/ft{k}/unet_seed42.pt", weights_only=False)["state_dict"])
train_same = states[0].keys() == states[1].keys() and all(torch.equal(states[0][x], states[1][x]) for x in states[0])
preds = []
for k in range(2):
    rep = predict(a.scan, f"{a.out}/pred{k}", device=a.device, weights_dir=a.weights_dir, save_prob=True)
    stem = rep["mask_file"][:-len("_cmb_mask.nii.gz")]
    preds.append((np.asarray(nib.load(rep["mask_file"]).dataobj), np.asarray(nib.load(stem + "_cmb_prob_grid.nii.gz").dataobj),
                  open(stem + "_lesions.json").read()))
pred_same = all(np.array_equal(preds[0][i], preds[1][i]) for i in (0, 1)) and preds[0][2] == preds[1][2]
res = dict(train_bit_identical=bool(train_same), predict_bit_identical=bool(pred_same), environment=T.environment())
print(json.dumps(res, indent=1))
json.dump(res, open(f"{a.out}/repeat_check.json", "w"), indent=1)
sys.exit(0 if train_same and pred_same else 1)
