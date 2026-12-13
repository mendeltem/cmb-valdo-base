"""Settings for the numbered scripts, read from .env (copy .env.example to .env). Needs no extra package.

Order: .env.example (defaults) < .env (your values) < environment variables of the same name.
Also holds the few helpers all scripts share: finding the files of one subject in the BIDS folder."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _read(path):
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


ENV = {**_read(HERE / ".env.example"), **_read(HERE / ".env")}
ENV.update({k: v for k, v in os.environ.items() if k.startswith("CMB_")})

BIDS = Path(ENV["CMB_BIDS_ROOT"]).expanduser().resolve()
OUT = Path(ENV["CMB_OUT"]).expanduser() if Path(ENV["CMB_OUT"]).expanduser().is_absolute() else BIDS / ENV["CMB_OUT"]
IMAGE_SUFFIX = ENV["CMB_IMAGE_SUFFIX"]
LABELS = ENV["CMB_LABELS"]
RATERS = [r.strip() for r in ENV["CMB_RATERS"].split(",") if r.strip()]
BRAINMASK = ENV["CMB_BRAINMASK"]
HD_BET = ENV["CMB_HD_BET"] == "1"
BIAS = ENV["CMB_BIAS"]
N_TRAIN = ENV["CMB_N_TRAIN"]
DRAW_SEED = int(ENV["CMB_DRAW_SEED"])
SEEDS = tuple(int(s) for s in ENV["CMB_SEEDS"].split(","))
EPOCHS = int(ENV["CMB_EPOCHS"]) if ENV["CMB_EPOCHS"] else None
LR = float(ENV["CMB_LR"]) if ENV["CMB_LR"] else None
WINDOWS = int(ENV["CMB_WINDOWS"])
DEVICE = ENV["CMB_DEVICE"]
FOLDS = int(ENV["CMB_FOLDS"])
FOLD_SEED = int(ENV["CMB_FOLD_SEED"])
MODEL = ENV["CMB_MODEL"] or None
MODE = ENV["CMB_MODE"]
DRY_RUN = ENV["CMB_DRY_RUN"] == "1"
SUBJECTS_TSV = OUT / "subjects.tsv"


def entities(image):
    """'sub-01_ses-1' from .../sub-01_ses-1_T2starw.nii.gz (subject and, if present, session)."""
    return image.name[: -len(f"_{IMAGE_SUFFIX}.nii.gz")]


def anat_dir(root, image):
    """the same sub-*/[ses-*/]anat folder as the image, below another root (a derivatives folder)."""
    return root / image.parent.relative_to(BIDS)


def read_subjects():
    """rows of subjects.tsv written by 01_check_bids.py"""
    if not SUBJECTS_TSV.exists():
        raise SystemExit(f"STOP: {SUBJECTS_TSV} is missing; run 01_check_bids.py first")
    lines = SUBJECTS_TSV.read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, line.split("\t"))) for line in lines[1:]]


def write_subjects(rows):
    head = list(rows[0])
    SUBJECTS_TSV.write_text("\n".join(["\t".join(head)] + ["\t".join(r[k] for k in head) for r in rows]) + "\n")


def train(rows, model_dir):
    """fine-tune (or train from scratch, CMB_MODE) stage 1 on the subjects in rows; writes model_dir/train.csv and the model"""
    model_dir.mkdir(parents=True, exist_ok=True)
    csv = model_dir / "train.csv"
    csv.write_text("image,label,mask\n" + "".join(f"{r['image']},{r['label']},{r['mask']}\n" for r in rows))
    print(f"   {MODE} on {len(rows)} scans -> {model_dir}")
    if DRY_RUN:
        return
    from cmb_valdo_base import train as T
    from cmb_valdo_base.weights import released
    base = released(None)["unet"] if MODE == "finetune" else None
    T.run(str(csv), str(model_dir), "finetune" if MODE == "finetune" else "scratch", base, SEEDS, EPOCHS, LR, DEVICE, BIAS, HD_BET,
          n_windows=WINDOWS)


def predict(rows, model_dir, out_root, force=False):
    """runs the whole detector (stage 1 of model_dir or the released model, then the released stage 2) on every subject in rows;
    output per subject in out_root/sub-*/[ses-*/]anat/, named like the image: *_cmb_mask.nii.gz, *_lesions.csv, *_report.json"""
    from cmb_valdo_base.cli import predict as run_one
    for r in rows:
        out = anat_dir(out_root, Path(r["image"]))
        done = out / (Path(r["image"]).name.replace(".nii.gz", "_cmb_mask.nii.gz"))
        if done.exists() and not force:
            print(f"   {r['subject']}: exists, skipped (--force to redo)")
            continue
        print(f"   predict {r['subject']} -> {out}")
        if not DRY_RUN:
            run_one(r["image"], str(out), r["mask"] or None, HD_BET, BIAS, str(model_dir) if model_dir else None, DEVICE)
