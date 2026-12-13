"""STEP 5: Cross-validation as in our study: every labelled subject is predicted by a model that never saw it.

The labelled subjects are split into CMB_FOLDS folds (random, CMB_FOLD_SEED). For each fold, CMB_N_TRAIN subjects are drawn
(CMB_DRAW_SEED) from the OTHER folds, stage 1 is fine-tuned on them, and the subjects of the fold are predicted.
Our study: 5 folds, 10 scans, three draws (CMB_DRAW_SEED 1, 7 and 42, run the script once per draw).
Writes <CMB_OUT>/cv_<mode>_n<N>_draw<seed>/folds.tsv, fold<k>/model/ and predictions/sub-*/anat/.
Then: python 06_evaluate.py <that folder>/predictions
Run: python 05_crossvalidate.py [--force]   (after 01 and 02)"""
import sys
import numpy as np
import settings as S

labelled = [r for r in S.read_subjects() if r.get("label")]
if len(labelled) < S.FOLDS:
    raise SystemExit(f"STOP: {len(labelled)} labelled subjects for {S.FOLDS} folds")
order = np.random.RandomState(S.FOLD_SEED).permutation(len(labelled))
fold_of = {labelled[i]["subject"]: k for k, part in enumerate(np.array_split(order, S.FOLDS)) for i in part}
root = S.OUT / f"cv_{S.MODE}_n{S.N_TRAIN}_draw{S.DRAW_SEED}"
root.mkdir(parents=True, exist_ok=True)
lines = ["subject\tfold\ttrained_in_folds"]
for k in range(S.FOLDS):
    test = [r for r in labelled if fold_of[r["subject"]] == k]
    pool = [r for r in labelled if fold_of[r["subject"]] != k]
    if S.N_TRAIN == "all":
        train = pool
    else:
        n = int(S.N_TRAIN)
        if n > len(pool):
            raise SystemExit(f"STOP: fold {k}: CMB_N_TRAIN={n}, but only {len(pool)} subjects outside the fold")
        train = [pool[i] for i in sorted(np.random.RandomState(S.DRAW_SEED + 1000 * k).choice(len(pool), n, replace=False))]
    assert not {r["subject"] for r in train} & {r["subject"] for r in test}, "a test subject is in the training set"
    print(f"-> fold {k}: train on {len(train)}, predict {len(test)}")
    S.train(train, root / f"fold{k}" / "model")
    S.predict(test, root / f"fold{k}" / "model", root / "predictions", force="--force" in sys.argv)
    lines += [f"{r['subject']}\t{k}\t{';'.join(t['subject'] for t in train)}" for r in test]
(root / "folds.tsv").write_text("\n".join(lines) + "\n")
print(f"-> every labelled subject predicted out of fold. Folds: {root / 'folds.tsv'}" + (" (dry run)" if S.DRY_RUN else ""))
