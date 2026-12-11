"""
neuron_dropping.py
Neuron-dropping curve (Stage 5): Bert->Lupo transfer accuracy as a function of
how many of Bert's neurons build the training RDM.

For each site count n, draw n of Bert's 134 neurons at random (N_ITER times),
rebuild Bert's RDM, train the SVM on it and test on Lupo's full RDM.

Two variants, selected with --mode:

  original  Same features as cross_monkey_svm.py, except
            that for orientation only the back-view ROWS are dropped and the
            back-view COLUMNS are kept as features (this is why its n=134 point
            is 61.7% rather than 62.9%). Has the diagonal shortcut.
	    This version was represented during my poster presentation.

  strict    Updated, leakage-free version: leave-one-view-out for identity and 
	    leave-one-identity-out for orientation, with held-out stimuli 
	    removed from the feature columns (see strict_transfer.py).

Usage:
    python3 neuron_dropping.py --data <csv folder> --out results --mode original
Writes results/neuron_dropping_<mode>.json
"""
import argparse
import json
import os

import numpy as np
from sklearn.svm import SVC

from load_data import load_population
from rdm import build_rdm

SITE_COUNTS = [1, 2, 3, 5, 8, 13, 20, 30, 40, 50, 59, 70, 85, 100, 120, 134]
SEED = 42


def make_svm():
    return SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED)


def svm_acc(Xtr, ytr, Xte, yte):
    clf = make_svm().fit(Xtr, ytr)
    return float(np.mean(clf.predict(Xte) == yte))


def original_scores(rdm_b, rdm_l, person, orient):
    keep = orient != "back"
    return (svm_acc(rdm_b, person, rdm_l, person),
            svm_acc(rdm_b[keep], orient[keep], rdm_l[keep], orient[keep]))


def strict_scores(rdm_b, rdm_l, person, orient):
    keep = orient != "back"
    correct = total = 0
    for v in sorted(set(orient[keep])):           # leave one view out
        te = orient == v
        tr = ~te & keep
        clf = make_svm()
        clf.fit(rdm_b[np.ix_(tr, tr)], person[tr])
        correct += np.sum(clf.predict(rdm_l[np.ix_(te, tr)]) == person[te]); total += te.sum()
    ident = correct / total
    correct = total = 0
    for k in sorted(set(person)):                 # leave one identity out
        te = (person == k) & keep
        tr = (person != k) & keep
        clf = make_svm()
        clf.fit(rdm_b[np.ix_(tr, tr)], orient[tr])
        correct += np.sum(clf.predict(rdm_l[np.ix_(te, tr)]) == orient[te]); total += te.sum()
    return float(ident), float(correct / total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--mode", choices=["original", "strict"], default="original")
    ap.add_argument("--n-iter", type=int, default=None,
                    help="draws per site count (default 100 original, 30 strict)")
    a = ap.parse_args()
    n_iter = a.n_iter or (100 if a.mode == "original" else 30)
    score = original_scores if a.mode == "original" else strict_scores

    pop = load_population(a.data, a.out, window="cross")
    # float32 and default_rng(42), as in the original script
    B, person, orient = pop["bert"].astype(np.float32), pop["person"], pop["orient"]
    rdm_l = build_rdm(pop["lupo"].astype(np.float32))
    rng = np.random.default_rng(SEED)

    curve = {}
    for n in SITE_COUNTS:
        reps = 1 if n >= B.shape[1] else n_iter   # only one way to pick all neurons
        ids, oris = [], []
        for _ in range(reps):
            # the original drew nothing at the full population
            cols = np.arange(B.shape[1]) if n >= B.shape[1] else rng.choice(B.shape[1], n, replace=False)
            i, o = score(build_rdm(B[:, cols]), rdm_l, person, orient)
            ids.append(i); oris.append(o)
        curve[n] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)),
                        "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                    for k, v in (("identity", ids), ("orientation", oris))}
        print(f"n={n:3d}  identity={np.mean(ids)*100:5.1f}%  orientation={np.mean(oris)*100:5.1f}%")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"neuron_dropping_{a.mode}.json"), "w") as f:
        json.dump({"mode": a.mode, "draws_per_count": n_iter, "curve": curve}, f, indent=2)


if __name__ == "__main__":
    main()
