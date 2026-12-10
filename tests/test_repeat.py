"""Exact repetition: the same input gives bit-identical outputs, the same seed gives bit-identical weights (CPU).
On a GPU the same holds on the same GPU model and versions (tools/repeat_check.py); across GPU models it does not."""
import json
import os

import nibabel as nib
import numpy as np
import torch

from cmb_valdo_base import train as T
from cmb_valdo_base.classifier import CandidateClassifier, CandidateNet
from cmb_valdo_base.cli import predict
from cmb_valdo_base.synthetic import phantom
from cmb_valdo_base.unet import build_unet, load_unet


def _phantom(tmp):
    img, truth, _ = phantom()
    nib.save(img, os.path.join(tmp, "scan.nii.gz")); nib.save(truth, os.path.join(tmp, "label.nii.gz"))
    open(os.path.join(tmp, "list.csv"), "w").write("image,label\nscan.nii.gz,label.nii.gz\n")


def _random_models():
    torch.manual_seed(0)
    return [build_unet().eval()], CandidateClassifier([CandidateNet().eval()], 0.5, dict(crop=[16, 32, 32]))


def test_predict_twice_identical(tmp_path):
    _phantom(str(tmp_path))
    outs = []
    for k in range(2):
        models, clf = _random_models()
        rep = predict(str(tmp_path / "scan.nii.gz"), str(tmp_path / f"out{k}"), bias="none", models=models, classifier=clf,
                      save_prob=True)
        outs.append((np.asarray(nib.load(rep["mask_file"]).dataobj),
                     np.asarray(nib.load(str(tmp_path / f"out{k}" / "scan_cmb_prob_grid.nii.gz")).dataobj),
                     open(str(tmp_path / f"out{k}" / "scan_lesions.json")).read()))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert np.array_equal(outs[0][1], outs[1][1])
    assert outs[0][2] == outs[1][2]


def test_train_twice_identical(tmp_path):
    _phantom(str(tmp_path))
    states = []
    for k in range(2):
        info = T.run(str(tmp_path / "list.csv"), str(tmp_path / f"m{k}"), "scratch", seeds=(3,), epochs=2, bias="none", n_windows=8)
        states.append(torch.load(str(tmp_path / f"m{k}" / info["members"][0]), weights_only=False)["state_dict"])
        assert "environment" in json.load(open(str(tmp_path / f"m{k}" / "model.json")))
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][key], states[1][key]) for key in states[0])
    load_unet(str(tmp_path / "m0" / "unet_seed3.pt"))


def test_finetune_starts_from_given_weights(tmp_path):
    _phantom(str(tmp_path))
    torch.save(dict(state_dict=build_unet().state_dict(), meta={}), str(tmp_path / "start.pt"))
    info = T.run(str(tmp_path / "list.csv"), str(tmp_path / "ft"), "finetune", base_members={7: str(tmp_path / "start.pt")},
                 seeds=(7,), epochs=1, bias="none", n_windows=4)
    assert info["mode"] == "finetune" and info["epochs"] == 1
