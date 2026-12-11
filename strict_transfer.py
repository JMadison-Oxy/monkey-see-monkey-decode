"""
strict_transfer.py
Stage 4: the leakage-free ("strict") cross-monkey transfer test, and the
controls used to diagnose the leak.

Why a strict test is needed
---------------------------
Stage 3 (cross_monkey_svm.py) trains on one monkey's RDM rows and tests on
the other monkey's rows for the SAME 200 stimuli. Row i of any RDM has a 0 at
column i, so in both monkeys the row for stimulus i dips at position i. A
classifier can partly match a test row to its training twin by where that
dip falls, without using any shared geometry. That inflates accuracy.

Strict tests (held-out stimuli never appear in training, and their columns
are removed from the features, so the dip cannot be used):
  identity     leave-one-view-out over the 7 non-back views (25-way)
  orientation  leave-one-identity-out over the 25 people (7-way, back removed)
Each is run in both directions (Bert->Lupo, Lupo->Bert) and within each
monkey (the "ceiling" for transfer).

Controls:
  scramble null      permute Lupo's stimulus order (rows and columns
                     together): breaks shared geometry, keeps the zero
                     diagonal. Measures what the shortcut alone is worth.
  diagonal masking   replace each diagonal 0 with its row mean (a cruder
                     fix, reported for comparison).
  permutation tests  1,000 test-label shuffles for each strict condition.
  bootstrap          Bert subsampled to 59 neurons, 100 times, strict tests
                     in both directions.

Usage:
    python3 strict_transfer.py --data <csv folder> --out results
Writes results/strict_transfer_results.json
"""
import argparse
import json
import os

import numpy as np
from sklearn.svm import SVC

from load_data import load_population
from rdm import build_rdm

SEED = 42          # SVM random_state
N_PERM = 1000
N_BOOT = 100
N_SCRAMBLE = 200


class Task:
    """Holds the labels and implements the two strict evaluations."""

    def __init__(self, person, orient):
        self.person, self.orient = person, orient
        self.keep = orient != "back"

    @staticmethod
    def _fit_predict(Xtr, ytr, Xte):
        clf = SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED)
        return clf.fit(Xtr, ytr).predict(Xte)

    def identity_predictions(self, rdm_train, rdm_test):
        """Leave-one-view-out. Returns (predictions, true labels) pooled over folds."""
        preds, truth = [], []
        for v in sorted(set(self.orient[self.keep])):
            te = self.orient == v
            tr = ~te & self.keep
            preds += list(self._fit_predict(rdm_train[np.ix_(tr, tr)], self.person[tr],
                                            rdm_test[np.ix_(te, tr)]))
            truth += list(self.person[te])
        return np.array(preds), np.array(truth)

    def orientation_predictions(self, rdm_train, rdm_test):
        """Leave-one-identity-out over non-back stimuli."""
        preds, truth = [], []
        for k in sorted(set(self.person)):
            te = (self.person == k) & self.keep
            tr = (self.person != k) & self.keep
            preds += list(self._fit_predict(rdm_train[np.ix_(tr, tr)], self.orient[tr],
                                            rdm_test[np.ix_(te, tr)]))
            truth += list(self.orient[te])
        return np.array(preds), np.array(truth)

    def identity(self, rdm_train, rdm_test):
        p, t = self.identity_predictions(rdm_train, rdm_test)
        return float(np.mean(p == t))

    def orientation(self, rdm_train, rdm_test):
        p, t = self.orientation_predictions(rdm_train, rdm_test)
        return float(np.mean(p == t))


def permutation_test(pred, truth, rng, n_perm=N_PERM):
    obs = float(np.mean(pred == truth))
    null = np.array([np.mean(pred == rng.permutation(truth)) for _ in range(n_perm)])
    return {"acc": obs, "p": float((1 + np.sum(null >= obs)) / (1 + n_perm)),
            "null_mean": float(null.mean()), "null_max": float(null.max())}


def summarize(vals):
    v = np.array(vals)
    return {"mean": float(v.mean()), "sd": float(v.std()),
            "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def mask_diagonal(rdm):
    """Replace each diagonal 0 with the mean of the row's off-diagonal entries."""
    out = rdm.copy()
    n = len(out)
    out[np.arange(n), np.arange(n)] = out.sum(axis=1) / (n - 1)
    return out


def svm_acc(Xtr, ytr, Xte, yte):
    clf = SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED).fit(Xtr, ytr)
    return float(np.mean(clf.predict(Xte) == yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the 193 raster CSVs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pop = load_population(a.data, a.out, window="cross")
    B, L = pop["bert"], pop["lupo"]
    person, orient = pop["person"], pop["orient"]
    task = Task(person, orient)
    rdm_b, rdm_l = build_rdm(B), build_rdm(L)
    res = {"chance": {"identity": 1 / 25, "orientation": 1 / 7}}

    # 1. Strict transfer and within-monkey ceilings
    res["strict"] = {
        "bert_to_lupo": {"identity": task.identity(rdm_b, rdm_l),
                         "orientation": task.orientation(rdm_b, rdm_l)},
        "lupo_to_bert": {"identity": task.identity(rdm_l, rdm_b),
                         "orientation": task.orientation(rdm_l, rdm_b)},
        "within_bert": {"identity": task.identity(rdm_b, rdm_b),
                        "orientation": task.orientation(rdm_b, rdm_b)},
        "within_lupo": {"identity": task.identity(rdm_l, rdm_l),
                        "orientation": task.orientation(rdm_l, rdm_l)},
    }
    for k, v in res["strict"].items():
        print(f"strict {k:13s} identity={v['identity']*100:5.1f}%  "
              f"orientation={v['orientation']*100:5.1f}%")

    # 2. Permutation tests. Generators and draw order match the original analysis:
    #    default_rng(1) for Bert->Lupo identity (then reused for the bootstrap),
    #    default_rng(11) for the other three conditions, in this order.
    rng1 = np.random.default_rng(1)
    res["permutation"] = {"bert_to_lupo_identity":
                          permutation_test(*task.identity_predictions(rdm_b, rdm_l), rng1)}
    rng11 = np.random.default_rng(11)
    res["permutation"]["lupo_to_bert_identity"] = permutation_test(
        *task.identity_predictions(rdm_l, rdm_b), rng11)
    res["permutation"]["bert_to_lupo_orientation"] = permutation_test(
        *task.orientation_predictions(rdm_b, rdm_l), rng11)
    res["permutation"]["lupo_to_bert_orientation"] = permutation_test(
        *task.orientation_predictions(rdm_l, rdm_b), rng11)
    for k, v in res["permutation"].items():
        print(f"permutation {k:26s} p={v['p']:.4f}  null mean={v['null_mean']*100:.1f}%  "
              f"null max={v['null_max']*100:.1f}%")

    # 3. Bootstrap: Bert subsampled to Lupo's 59 neurons (continues rng1)
    n = L.shape[1]
    boot = {"b59_to_lupo": {"identity": [], "orientation": []},
            "lupo_to_b59": {"identity": [], "orientation": []}}
    for i in range(N_BOOT):
        rdm_b59 = build_rdm(B[:, rng1.choice(B.shape[1], n, replace=False)])
        boot["b59_to_lupo"]["identity"].append(task.identity(rdm_b59, rdm_l))
        boot["lupo_to_b59"]["identity"].append(task.identity(rdm_l, rdm_b59))
        boot["b59_to_lupo"]["orientation"].append(task.orientation(rdm_b59, rdm_l))
        boot["lupo_to_b59"]["orientation"].append(task.orientation(rdm_l, rdm_b59))
        if (i + 1) % 25 == 0:
            print(f"  bootstrap {i + 1}/{N_BOOT}")
    res["bootstrap_59"] = {"n_iterations": N_BOOT,
                           **{k: {t: summarize(v) for t, v in d.items()} for k, d in boot.items()}}
    for k, d in boot.items():
        for t, v in d.items():
            print(f"strict bootstrap {k:12s} {t:11s} {np.mean(v)*100:5.1f}% +/- {np.std(v)*100:.1f}")

    # 4. Controls on the original (non-strict) setup
    keep = task.keep
    ctrl = {}
    for name, (ra, rb) in {"bert_to_lupo": (rdm_b, rdm_l), "lupo_to_bert": (rdm_l, rdm_b)}.items():
        rak, rbk = ra[np.ix_(keep, keep)], rb[np.ix_(keep, keep)]
        ctrl[name] = {
            "diagonal_masked_identity": svm_acc(mask_diagonal(ra), person, mask_diagonal(rb), person),
            "diagonal_masked_orientation": svm_acc(mask_diagonal(rak), orient[keep],
                                                   mask_diagonal(rbk), orient[keep]),
        }
    rng0 = np.random.default_rng(0)
    scrambled = []
    for _ in range(N_SCRAMBLE):
        p = rng0.permutation(len(rdm_l))
        scrambled.append(svm_acc(rdm_b, person, rdm_l[np.ix_(p, p)], person))
    ctrl["scramble_null_bert_to_lupo_identity"] = {
        "n_scrambles": N_SCRAMBLE, "mean": float(np.mean(scrambled)), "max": float(np.max(scrambled))}
    res["controls"] = ctrl
    print(f"diagonal-masked identity: B->L {ctrl['bert_to_lupo']['diagonal_masked_identity']*100:.1f}%  "
          f"L->B {ctrl['lupo_to_bert']['diagonal_masked_identity']*100:.1f}%")
    print(f"scramble null (B->L identity): mean {np.mean(scrambled)*100:.1f}%  "
          f"max {np.max(scrambled)*100:.1f}%")

    with open(os.path.join(a.out, "strict_transfer_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
