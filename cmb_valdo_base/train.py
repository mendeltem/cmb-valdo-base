"""Stage 1 training: fine-tune the released U-Net on your own labelled scans, or train it from scratch.

Recipe (the one of the published runs, nothing tuned here):
  * every scan goes through the same preprocessing as prediction (``preprocess.preprocess``); the label is put on the same
    0.5 x 0.5 x 1 mm grid by nearest neighbour;
  * per epoch 800 random windows of 38 x 62 x 94 voxels (z, y, x): 60 % centred near a voxel of a random labelled
    microbleed (each microbleed equally likely, so large ones do not dominate), 25 % on a random brain voxel, 15 % anywhere;
    the target voxel lies at a random place at least 4 voxels inside the window; random flips along each axis;
  * batch 4, loss 0.5 * binary cross-entropy + 0.5 * soft Dice, AdamW (weight decay 1e-4), cosine learning-rate schedule,
    the weights after the last epoch are kept (no validation set needed);
  * fine-tuning: start from the released weights, 30 epochs, learning rate 1e-4;
    from scratch: random start, 60 epochs, learning rate 3e-4.
Scans without any microbleed are fine: they only add brain and background windows.

The result is a model folder (one file per member plus ``model.json``) that ``cmb-valdo-base predict --model-dir`` reads.
Stage 2 stays the released classifier: the published runs fine-tuned stage 1 only.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import List, Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from . import __version__
from .infer import N26, PATCH
from .preprocess import preprocess, to_grid
from .unet import build_unet, load_unet

RECIPE = dict(n_windows=800, batch=4, lesion_share=0.6, brain_share=0.25, edge=4, weight_decay=1e-4)
FINETUNE = dict(epochs=30, lr=1e-4)
SCRATCH = dict(epochs=60, lr=3e-4)


def read_list(path: str) -> List[dict]:
    """CSV with a header: ``image,label`` and optionally ``mask`` (brain mask). Relative paths are relative to the CSV."""
    base = os.path.dirname(os.path.abspath(path))
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("image") or not r.get("label"):
                raise ValueError(f"{path}: every row needs 'image' and 'label' (got {r})")
            fix = lambda p: p if not p or os.path.isabs(p) else os.path.join(base, p)
            rows.append(dict(image=fix(r["image"]), label=fix(r["label"]), mask=fix(r.get("mask") or "")))
    if not rows:
        raise ValueError(f"{path}: no scans listed")
    return rows


def label_on_grid(case, label_path: str) -> np.ndarray:
    """The label (any value > 0 = microbleed) on the cropped grid of the case, nearest neighbour."""
    lab = nib.as_closest_canonical(nib.load(label_path))
    arr = np.asarray(lab.dataobj)
    arr = arr[..., 0] if arr.ndim == 4 else arr
    if arr.shape != case.canonical.shape[:3]:
        raise ValueError(f"{label_path}: shape {arr.shape} differs from the image {case.canonical.shape[:3]}")
    full = to_grid((arr > 0).astype(np.float32), case.r, case.off, case.full_shape, order=0)
    hi = case.lo + np.array(case.image.shape)
    return np.ascontiguousarray(full[tuple(slice(int(a), int(b)) for a, b in zip(case.lo, hi))] > 0.5)


def prepare(rows: List[dict], bias: str = "auto", hd_bet: bool = False, cache: Optional[str] = None, log=print) -> List[dict]:
    """Preprocess every scan once; arrays in (z, y, x) as the network sees them. ``cache``: folder for .npz copies."""
    out = []
    for i, r in enumerate(rows, 1):
        key = os.path.basename(r["image"]).split(".nii")[0]
        cached = os.path.join(cache, f"{i:04d}_{key}.npz") if cache else None
        if cached and os.path.exists(cached):
            z = np.load(cached)
            img, frs, lab = z["image"], z["frst"], z["label"]
        else:
            log(f"[{i}/{len(rows)}] preprocessing {r['image']}")
            case = preprocess(r["image"], r["mask"] or None, bias, hd_bet, log=lambda m: log("   " + m))
            lab_xyz = label_on_grid(case, r["label"])
            turn = lambda a: np.ascontiguousarray(a.transpose(2, 1, 0))
            img, frs, lab = turn(case.image).astype(np.float32), turn(case.frst).astype(np.float32), turn(lab_xyz).astype(np.uint8)
            if cached:
                os.makedirs(cache, exist_ok=True)
                np.savez_compressed(cached, image=img, frst=frs, label=lab)
        labels, n = ndimage.label(lab, structure=N26)
        out.append(dict(name=key, image=img, frst=frs, label=lab, cmb=[np.argwhere(labels == j) for j in range(1, n + 1)]))
        log(f"   {key}: grid {list(img.shape)} (z, y, x), {n} microbleed(s)")
    return out


def _start(c, shape, rng):
    st = []
    for i in range(3):
        o = rng.randint(RECIPE["edge"], max(PATCH[i] - RECIPE["edge"], RECIPE["edge"] + 1))
        st.append(int(min(max(c[i] - o, 0), max(shape[i] - PATCH[i], 0))))
    return tuple(st)


def _cut(a, s):
    z, y, x = s
    p = a[z:z + PATCH[0], y:y + PATCH[1], x:x + PATCH[2]]
    if p.shape != PATCH:
        p = np.pad(p, [(0, PATCH[i] - p.shape[i]) for i in range(3)])
    return p


def sample_windows(cases: List[dict], rng: np.random.RandomState, n: int):
    """One epoch of training windows: (n, 2, *PATCH) inputs and (n, 1, *PATCH) targets, shuffled."""
    cmb = [(ci, j) for ci, c in enumerate(cases) for j in range(len(c["cmb"]))]
    n_lesion, n_brain = int(n * RECIPE["lesion_share"]), int(n * RECIPE["brain_share"])
    xs, ys = np.empty((n, 2) + PATCH, np.float32), np.empty((n, 1) + PATCH, np.float32)
    for j in range(n):
        if j < n_lesion and cmb:
            ci, k = cmb[rng.randint(len(cmb))]
            vox = cases[ci]["cmb"][k]; c = vox[rng.randint(len(vox))]
        else:
            ci = rng.randint(len(cases)); img = cases[ci]["image"]
            for _ in range(50):
                c = tuple(rng.randint(d) for d in img.shape)
                if j >= n_lesion + n_brain or img[c] != 0:
                    break
        case = cases[ci]; st = _start(c, case["image"].shape, rng)
        p = np.stack([_cut(case["image"], st), _cut(case["frst"], st)], 0)
        t = _cut(case["label"], st)[None].astype(np.float32)
        for ax in (1, 2, 3):
            if rng.rand() < 0.5:
                p, t = np.flip(p, ax), np.flip(t, ax)
        xs[j], ys[j] = p, t
    order = rng.permutation(n)
    return torch.from_numpy(xs[order]), torch.from_numpy(ys[order])


def loss_bce_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    pf, tf = p.flatten(1), target.flatten(1)
    dice = 1 - (2 * (pf * tf).sum(1) + 1.0) / (pf.sum(1) + tf.sum(1) + 1.0)
    return 0.5 * bce + 0.5 * dice.mean()


def deterministic() -> None:
    """Same seed, same data, same hardware and versions -> bit-identical weights: deterministic cuDNN and cuBLAS kernels.
    PyTorch has no 'deterministic' label for the CUDA backward of max pooling and would stop; our poolings have
    stride = kernel, so no two windows share a voxel and its atomic adds never collide. It therefore only warns
    (warn_only), and tools/repeat_check.py proves bit-identity on the GPU. Different GPU models still differ in the
    last bits (measured: an A100 and an L40S gave classifier thresholds 0.45 and 0.50 from the same seeds)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment() -> dict:
    """What a bit-identical repetition needs to match."""
    import platform
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=gpu, threads=torch.get_num_threads())


def train_member(cases: List[dict], seed: int, start: Optional[str], epochs: int, lr: float, device: str,
                 n_windows: int = RECIPE["n_windows"], log=print):
    """One network. ``start``: weight file to fine-tune from, or None for a random start. Returns (model, history)."""
    deterministic()
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    model = load_unet(start, "cpu") if start else build_unet()
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=RECIPE["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train(); losses = []
        xb, yb = sample_windows(cases, rng, n_windows)
        for b in range(0, len(xb), RECIPE["batch"]):
            x, y = xb[b:b + RECIPE["batch"]].to(device), yb[b:b + RECIPE["batch"]].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                loss = loss_bce_dice(model(x).float(), y)
            loss.backward(); opt.step(); losses.append(float(loss))
        sched.step()
        history.append(dict(epoch=ep, loss=round(float(np.mean(losses)), 4)))
        log(f"   seed {seed} epoch {ep:3d}/{epochs} loss {history[-1]['loss']:.4f} [{time.time() - t0:.0f} s]")
    return model.eval(), history


def run(list_csv: str, out_dir: str, mode: str, base_members: Optional[dict] = None, seeds=(42, 1), epochs: Optional[int] = None,
        lr: Optional[float] = None, device: str = "cpu", bias: str = "auto", hd_bet: bool = False,
        n_windows: int = RECIPE["n_windows"], log=None) -> dict:
    """``mode``: 'finetune' (needs ``base_members`` = {seed: weight file}) or 'scratch'. Writes the model folder."""
    t0 = time.time()
    log = log or (lambda m: print(f"[cmb-valdo-base {time.time() - t0:7.1f} s] {m}", file=sys.stderr, flush=True))
    if device.startswith("cuda") and not torch.cuda.is_available():
        log("CUDA requested but not available, using the CPU (slow: hours per epoch for a 22.5 M parameter network)")
        device = "cpu"
    default = FINETUNE if mode == "finetune" else SCRATCH
    epochs, lr = epochs or default["epochs"], lr or default["lr"]
    os.makedirs(out_dir, exist_ok=True)
    rows = read_list(list_csv)
    cases = prepare(rows, bias, hd_bet, cache=os.path.join(out_dir, "cache"), log=log)
    n_cmb = sum(len(c["cmb"]) for c in cases)
    if n_cmb == 0:
        raise ValueError("none of the labels contains a microbleed; the network would only learn to say no")
    log(f"{len(cases)} scans, {n_cmb} microbleeds; {mode}, {epochs} epochs, lr {lr}, seeds {list(seeds)}, device {device}")
    members, histories = [], {}
    for seed in seeds:
        start = base_members[seed] if mode == "finetune" else None
        model, hist = train_member(cases, seed, start, epochs, lr, device, n_windows, log)
        name = f"unet_seed{seed}.pt"
        meta = dict(environment=environment(), mode=mode, seed=seed, start=os.path.basename(start) if start else None, epochs=epochs, lr=lr,
                    n_scans=len(cases), n_microbleeds=n_cmb, recipe=RECIPE, version=__version__)
        torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, meta=meta), os.path.join(out_dir, name))
        members.append(name); histories[seed] = hist
    info = dict(members=members, environment=environment(), mode=mode, epochs=epochs, lr=lr, scans=[r["image"] for r in rows], n_microbleeds=n_cmb,
                history=histories, version=__version__, duration_s=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(out_dir, "model.json"), "w"), indent=1)
    log(f"done: {out_dir} ({', '.join(members)})")
    return info
