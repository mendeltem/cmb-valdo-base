"""cmb-valdo-base: find cerebral microbleeds on T2*-GRE MRI, and adapt the model to your own scans.

    cmb-valdo-base predict  -i scan.nii.gz -o out/ [--mask brain.nii.gz | --hd-bet] [--model-dir my_model/]
    cmb-valdo-base finetune --list train.csv -o my_model/ [--device cuda]
    cmb-valdo-base train    --list train.csv -o my_model/ [--device cuda]
    cmb-valdo-base selftest

``train.csv`` has the columns ``image,label`` and optionally ``mask`` (one row per scan; label = microbleed mask, any value > 0).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np
import torch

from . import __version__
from .classifier import CandidateClassifier, CandidateNet, candidate_cubes
from .infer import CANDIDATES, components, quantise, sliding_window
from .postprocess import grid_to_native, lesion_table, save_grid, save_native, write_tables
from .preprocess import preprocess
from .unet import build_unet, load_unet
from .weights import released


def _stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            return base[:-len(ext)]
    return os.path.splitext(base)[0]


def _log(t0: float):
    return lambda m: print(f"[cmb-valdo-base {time.time() - t0:7.1f} s] {m}", file=sys.stderr, flush=True)


def _device(device: str, log) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        log("CUDA requested but not available, using the CPU")
        return "cpu"
    return device


def load_models(model_dir: str | None, weights_dir: str | None, device: str, download: bool = True):
    """U-Net members (released, or a fine-tuned model folder) and the released classifier."""
    rel = released(weights_dir, download)
    if model_dir:
        info = json.load(open(os.path.join(model_dir, "model.json")))
        paths = [os.path.join(model_dir, f) for f in info["members"]]
    else:
        paths = [rel["unet"][s] for s in sorted(rel["unet"], reverse=True)]
    return [load_unet(p, device) for p in paths], [os.path.basename(p) for p in paths], CandidateClassifier.load(rel["classifier"], device)


def predict(input_path: str, out_dir: str, mask: str | None = None, hd_bet: bool = False, bias: str = "auto",
            model_dir: str | None = None, device: str = "cpu", batch: int = 4, threads: int | None = None,
            weights_dir: str | None = None, download: bool = True, save_prob: bool = False,
            models=None, classifier=None, log=None) -> dict:
    """The whole chain for one scan. ``models`` / ``classifier`` may be passed directly (tests)."""
    t0 = time.time()
    log = log or _log(t0)
    if threads:
        torch.set_num_threads(threads)
    device = _device(device, log)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, _stem(input_path))
    if models is None:
        models, member_files, classifier = load_models(model_dir, weights_dir, device, download)
    else:
        member_files = ["in-memory"] * len(models)
    log(f"stage 1: {len(models)} U-Net member(s) {member_files}; stage 2 threshold {classifier.threshold:.2f}; device {device}")

    case = preprocess(input_path, mask, bias, hd_bet, tempfile.mkdtemp(prefix="cmb_valdo_base_"), log)
    t1 = time.time()
    prob = quantise(sliding_window(models, case.image, case.frst, device, batch, log))
    t_inf = round(time.time() - t1, 1)
    labels, rows, n_giant = components(prob, **CANDIDATES)
    scores = classifier.score(candidate_cubes(case.image, case.frst, prob, rows), device)
    for r, s in zip(rows, scores):
        r["score"] = float(s)
        r["accepted"] = bool(s >= classifier.threshold)
        r["rejected_by"] = None if r["accepted"] else "classifier"
    accepted = [r["id"] for r in rows if r["accepted"]]
    mask_native = grid_to_native(case, np.isin(labels, accepted).astype(np.uint8), order=0)
    save_native(case, mask_native, stem + "_cmb_mask.nii.gz", np.uint8)
    if save_prob:
        save_grid(case, np.round(prob * 255).astype(np.uint8), stem + "_cmb_prob_grid.nii.gz", np.uint8)
    write_tables(lesion_table(case, rows), stem)
    report = dict(version=__version__, input=os.path.abspath(input_path), members=member_files, model_dir=model_dir,
                  device=device, preprocessing=case.info, candidates=CANDIDATES, classifier_threshold=classifier.threshold,
                  n_candidates=len(rows), n_microbleeds=len(accepted), giant_components_dropped=n_giant,
                  mask_file=stem + "_cmb_mask.nii.gz", lesions_file=stem + "_lesions.csv",
                  timings=dict(inference_s=t_inf, total_s=round(time.time() - t0, 1)),
                  environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                   gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                                   threads=torch.get_num_threads()))
    json.dump(report, open(stem + "_report.json", "w"), indent=1)
    log(f"{len(accepted)} microbleed(s) from {len(rows)} candidate(s) -> {stem}_cmb_mask.nii.gz")
    return report


def selftest(device: str = "cpu") -> bool:
    """Synthetic phantom through predict and two training epochs, random weights, no download: tests the plumbing only."""
    import nibabel as nib
    from .synthetic import phantom
    from . import train as T
    tmp = tempfile.mkdtemp(prefix="cmb_valdo_base_selftest_")
    img, truth, _ = phantom()
    nib.save(img, os.path.join(tmp, "scan.nii.gz")); nib.save(truth, os.path.join(tmp, "label.nii.gz"))
    torch.manual_seed(0)
    clf = CandidateClassifier([CandidateNet().eval()], 0.5, dict(crop=[16, 32, 32]))
    rep = predict(os.path.join(tmp, "scan.nii.gz"), os.path.join(tmp, "out"), bias="none", models=[build_unet().eval()],
                  classifier=clf, device=device)
    out = nib.load(rep["mask_file"])
    ok_predict = out.shape == img.shape and np.allclose(out.affine, img.affine)
    open(os.path.join(tmp, "list.csv"), "w").write("image,label\nscan.nii.gz,label.nii.gz\n")
    info = T.run(os.path.join(tmp, "list.csv"), os.path.join(tmp, "model"), "scratch", seeds=(0,), epochs=2, device=device,
                 bias="none", n_windows=8)
    ok_train = os.path.exists(os.path.join(tmp, "model", info["members"][0]))
    if ok_train:
        load_unet(os.path.join(tmp, "model", info["members"][0]))
    ok = ok_predict and ok_train
    print(f"SELFTEST {'PASSED' if ok else 'FAILED'}: predict {'ok' if ok_predict else 'FAILED'}, train {'ok' if ok_train else 'FAILED'} "
          f"(random weights, counts mean nothing); files in {tmp}")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cmb-valdo-base", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"cmb-valdo-base {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--device", default="cpu", help="cpu (default) or cuda")
        p.add_argument("--bias", choices=["auto", "fsl", "n4", "none"], default="auto",
                       help="bias-field correction: FSL fast (what the model was trained with), N4 (SimpleITK) or none; auto = first available")
        p.add_argument("--hd-bet", action="store_true", help="brain mask with HD-BET (must be installed); default: --mask, else image > 0")
        p.add_argument("--weights-dir", help="folder for the released weight files (default ~/.cache/cmb_valdo_base)")

    p = sub.add_parser("predict", help="find microbleeds in one scan")
    p.add_argument("-i", "--input", required=True, help="T2*-GRE volume (NIfTI)")
    p.add_argument("-o", "--out", default=".", help="output folder")
    p.add_argument("--mask", help="brain mask in the space of the input (recommended)")
    p.add_argument("--model-dir", help="a model folder from finetune/train (default: the released model)")
    p.add_argument("--save-prob", action="store_true", help="also write the stage-1 probability map (0.5 x 0.5 x 1 mm grid)")
    p.add_argument("--threads", type=int, help="torch CPU threads")
    p.add_argument("--batch", type=int, default=4, help="windows per forward pass")
    common(p)
    for name, text in (("finetune", "adapt the released stage 1 to your labelled scans (30 epochs, lr 1e-4)"),
                       ("train", "train stage 1 from scratch on your labelled scans (60 epochs, lr 3e-4)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--list", required=True, help="CSV with columns image,label[,mask]")
        p.add_argument("-o", "--out", required=True, help="model folder to write")
        p.add_argument("--epochs", type=int, help="override the number of epochs")
        p.add_argument("--lr", type=float, help="override the learning rate")
        p.add_argument("--seeds", type=int, nargs="+", default=[42, 1], help="members to train (default 42 1; one member is twice as fast)")
        common(p)
    p = sub.add_parser("selftest", help="synthetic run with random weights, no download")
    p.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    if a.command == "selftest":
        return 0 if selftest(a.device) else 1
    if a.command == "predict":
        predict(a.input, a.out, a.mask, a.hd_bet, a.bias, a.model_dir, a.device, a.batch, a.threads, a.weights_dir,
                save_prob=a.save_prob)
        return 0
    from . import train as T
    base = released(a.weights_dir)["unet"] if a.command == "finetune" else None
    if base is not None:
        missing = [s for s in a.seeds if s not in base]
        if missing:
            ap.error(f"finetune starts from the released members {sorted(base)}; no released member for seed(s) {missing}")
    T.run(a.list, a.out, "finetune" if a.command == "finetune" else "scratch", base, tuple(a.seeds), a.epochs, a.lr,
          a.device, a.bias, a.hd_bet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
