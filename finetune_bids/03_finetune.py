"""STEP 3: Fine-tune stage 1 on your labelled scans.

Takes CMB_N_TRAIN labelled subjects (random draw CMB_DRAW_SEED; "all" = every labelled subject) and fine-tunes the released
stage 1 on them (CMB_MODE=scratch: from random weights). Stage 2 stays the released classifier.
Model folder: <CMB_OUT>/models/<mode>_n<N>_draw<seed>/ (model.json, unet_seed*.pt, train.csv with the scans used).
Evaluate this model only on subjects that are NOT in its train.csv (05_crossvalidate.py does that for you).
Run: python 03_finetune.py   (after 01 and 02)"""
import numpy as np
import settings as S

labelled = [r for r in S.read_subjects() if r.get("label")]
if not labelled:
    raise SystemExit("STOP: no labelled subject; run 01_check_bids.py and 02_union_labels.py first")
if S.N_TRAIN == "all":
    chosen = labelled
else:
    n = int(S.N_TRAIN)
    if n > len(labelled):
        raise SystemExit(f"STOP: CMB_N_TRAIN={n}, but only {len(labelled)} labelled subjects")
    chosen = [labelled[i] for i in sorted(np.random.RandomState(S.DRAW_SEED).choice(len(labelled), n, replace=False))]
model_dir = S.OUT / "models" / f"{S.MODE}_n{len(chosen) if S.N_TRAIN != 'all' else 'all'}_draw{S.DRAW_SEED}"
print(f"-> {S.MODE}: {len(chosen)} of {len(labelled)} labelled subjects: {', '.join(r['subject'] for r in chosen)}")
S.train(chosen, model_dir)
print(f"-> model: {model_dir}" + ("  (dry run: only train.csv written)" if S.DRY_RUN else ""))
