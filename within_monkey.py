"""
within_monkey.py
Stage 1: within-monkey identity decoding (formerly fci_full_pipeline.py).

For each monkey separately, decode which of the 25 people a face belongs to
from that monkey's own AM population responses. Two classifiers are compared:
  - RBF SVM (C=10, gamma='scale')
  - MLP with hidden layers (64, 32), early stopping, max 300 iterations

This was the project's first analysis on the Freiwald-Tsao data. The MLP
stayed near chance (175 training examples is far too few for a network this
size), so every later stage uses only the SVM. The MLP is kept here as a
vestigial record of that experiment.

Two evaluations, both testing view invariance:
  leave-one-orientation-out  train on 7 head orientations (175 images),
                             test on the held-out orientation (25 images)
  view generalization        train on front + both 3/4 views (75 images),
                             test on the other 5 views (125 images)
Features are standardized per neuron, with the scaler fitted on the
training fold only.

Usage:
    python3 within_monkey.py --data <csv folder> --out results
Writes results/within_monkey_results.json
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from load_data import load_population

FRONTAL = {"front", "left 3/4", "right 3/4"}
SEED = 42


def make_svm():
    return SVC(kernel="rbf", C=10, gamma="scale")


def make_mlp():
    return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                         random_state=SEED, early_stopping=True)


def fit_score(make_model, Xtr, ytr, Xte, yte):
    scaler = StandardScaler().fit(Xtr)
    model = make_model().fit(scaler.transform(Xtr), ytr)
    return float(accuracy_score(yte, model.predict(scaler.transform(Xte))))


def leave_one_orientation_out(X, person, orient):
    rows = []
    for held in sorted(set(orient)):
        te = orient == held
        tr = ~te
        svm = fit_score(make_svm, X[tr], person[tr], X[te], person[te])
        mlp = fit_score(make_mlp, X[tr], person[tr], X[te], person[te])
        rows.append({"orientation": str(held), "svm": round(svm, 4),
                     "mlp": round(mlp, 4), "n_test": int(te.sum())})
        print(f"    {held:14s} n={te.sum():3d}  SVM={svm:.3f}  MLP={mlp:.3f}")
    return {"mean_svm": round(float(np.mean([r["svm"] for r in rows])), 4),
            "mean_mlp": round(float(np.mean([r["mlp"] for r in rows])), 4),
            "chance": round(1 / len(set(person)), 4),
            "per_orientation": rows}


def view_generalization(X, person, orient):
    tr = np.array([o in FRONTAL for o in orient])
    te = ~tr
    return {"svm": round(fit_score(make_svm, X[tr], person[tr], X[te], person[te]), 4),
            "mlp": round(fit_score(make_mlp, X[tr], person[tr], X[te], person[te]), 4),
            "chance": round(1 / len(set(person[te])), 4),
            "n_train": int(tr.sum()), "n_test": int(te.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the 193 raster CSVs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pop = load_population(a.data, a.out, window="within")
    person, orient = pop["person"], pop["orient"]
    results = {}
    for monkey in ("bert", "lupo"):
        X = pop[monkey]
        print(f"\n{monkey}: {X.shape[0]} stimuli x {X.shape[1]} sites")
        print("  leave-one-orientation-out:")
        looo = leave_one_orientation_out(X, person, orient)
        vg = view_generalization(X, person, orient)
        print(f"  mean  SVM={looo['mean_svm']:.3f}  MLP={looo['mean_mlp']:.3f}  "
              f"(chance {looo['chance']:.3f})")
        print(f"  view generalization  SVM={vg['svm']:.3f}  MLP={vg['mlp']:.3f}")
        results[f"{monkey}_am"] = {
            "n_sites": int(X.shape[1]), "n_stimuli": int(X.shape[0]),
            "n_identities": int(len(set(person))), "n_orientations": int(len(set(orient))),
            "leave_one_orientation_out": looo, "view_generalization": vg}

    with open(os.path.join(a.out, "within_monkey_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
