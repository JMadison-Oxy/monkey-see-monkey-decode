"""
cross_monkey_svm.py
Zero-shot cross-monkey decoding (Stage 3) and 59-neuron bootstrap (Stage 5).

Train an RBF SVM on one monkey's RDM rows, test it unchanged on the other
monkey's RDM rows. Both monkeys saw the same 200 stimuli, so both RDMs are
200 x 200 and share a feature space even though Bert has 134 neurons and Lupo 59.

Tasks
  identity     25-way, all 200 stimuli, chance 4.0%
  orientation  7-way, back-of-head stimuli removed (rows and columns), chance 14.3%

Significance: the trained SVM's predictions are fixed and the test labels are
shuffled N_PERM times; p = (1 + #null >= observed) / (1 + N_PERM).

RDM correlation: Spearman rho between the upper triangles of the two monkeys'
RDMs, with a Mantel test (stimulus labels of one RDM permuted jointly over
rows and columns, N_MANTEL times) for significance.

Subsampling: Bert is subsampled to 59 neurons (Lupo's count) N_BOOT times and
transfer is rerun in both directions, to separate neural population size from the
individual animal.

Usage:
    python3 cross_monkey_svm.py --data <csv folder> --out results
Writes results/cross_monkey_results.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.svm import SVC

from load_data import load_population
from rdm import build_rdm, subset

N_PERM = 1000
N_BOOT = 500
SEED = 42        # SVM random_state and permutation-test generator
MANTEL_SEED = 3
N_MANTEL = 1000
BOOT_SEED = 0    # bootstrap generator: np.random.default_rng(0)


def make_svm():
    return SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED)


def transfer(rdm_train, rdm_test, labels):
    """Fit on rdm_train rows, predict rdm_test rows. Returns (accuracy, predictions)."""
    clf = make_svm().fit(rdm_train, labels)
    pred = clf.predict(rdm_test)
    return float(np.mean(pred == labels)), pred


def permutation_p(pred, labels, n_perm=N_PERM):
    # Fresh default_rng(42) for every test
    rng = np.random.default_rng(SEED)
    obs = np.mean(pred == labels)
    null = np.array([np.mean(pred == rng.permutation(labels)) for _ in range(n_perm)])
    p = (1 + np.sum(null >= obs)) / (1 + n_perm)   
    return float(p), float(null.mean()), float(null.max())


def run_tasks(rdm_a, rdm_b, person, orient, permute=False):
    """Transfer A -> B for identity and orientation. With rng, add permutation tests."""
    keep = orient != "back"
    out = {}
    acc, pred = transfer(rdm_a, rdm_b, person)
    out["identity"] = {"acc": acc}
    if permute:
        p, m, mx = permutation_p(pred, person)
        out["identity"].update(p=p, null_mean=m, null_max=mx)
    idx = np.where(keep)[0]
    acc, pred = transfer(subset(rdm_a, idx), subset(rdm_b, idx), orient[keep])
    out["orientation"] = {"acc": acc}
    if permute:
        p, m, mx = permutation_p(pred, orient[keep])
        out["orientation"].update(p=p, null_mean=m, null_max=mx)
    return out


def rdm_correlation(rdm_a, rdm_b, keep=None, n_perm=N_MANTEL):
    """Spearman rho between RDM upper triangles, with a Mantel permutation test."""
    if keep is not None:
        rdm_a, rdm_b = rdm_a[np.ix_(keep, keep)], rdm_b[np.ix_(keep, keep)]
    iu = np.triu_indices(len(rdm_a), 1)
    rho = spearmanr(rdm_a[iu], rdm_b[iu])[0]
    rng = np.random.default_rng(MANTEL_SEED)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(rdm_b))
        null.append(spearmanr(rdm_a[iu], rdm_b[np.ix_(p, p)][iu])[0])
    null = np.array(null)
    return {"rho": float(rho), "n_pairs": int(len(iu[0])),
            "p": float((1 + np.sum(null >= rho)) / (1 + n_perm)),
            "null_mean": float(null.mean()), "null_max": float(null.max())}


def summarize(vals):
    v = np.array(vals)
    return {"mean": float(v.mean()), "sd": float(v.std()),
            "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pop = load_population(a.data, a.out, window="cross")
    # float32, (affects the last digit of a few runs)
    B, L = pop["bert"].astype(np.float32), pop["lupo"].astype(np.float32)
    person, orient = pop["person"], pop["orient"]
    rdm_b, rdm_l = build_rdm(B), build_rdm(L)

    res = {"chance": {"identity": 1 / 25, "orientation": 1 / 7},
           "n_sites": {"bert": int(B.shape[1]), "lupo": int(L.shape[1])},
           "n_permutations": N_PERM}
    res["bert_to_lupo"] = run_tasks(rdm_b, rdm_l, person, orient, permute=True)
    res["lupo_to_bert"] = run_tasks(rdm_l, rdm_b, person, orient, permute=True)
    for d in ("bert_to_lupo", "lupo_to_bert"):
        for t in ("identity", "orientation"):
            r = res[d][t]
            print(f"{d:13s} {t:11s} acc={r['acc']*100:5.1f}%  p={r['p']:.4f}  "
                  f"null mean={r['null_mean']*100:.1f}%")

    # Direct geometric agreement between the two monkeys' RDMs
    res["rdm_correlation"] = {"all_200": rdm_correlation(rdm_b, rdm_l),
                              "excluding_back": rdm_correlation(rdm_b, rdm_l, keep=orient != "back")}
    for k, r in res["rdm_correlation"].items():
        print(f"RDM Spearman ({k}): rho={r['rho']:.3f} over {r['n_pairs']} pairs, "
              f"Mantel p={r['p']:.4f}, null max={r['null_max']:.3f}")

    # Bootstrap: Bert subsampled to Lupo's neuron count
    n = L.shape[1]
    rng = np.random.default_rng(BOOT_SEED)
    boot = {"b59_to_lupo": {"identity": [], "orientation": []},
            "lupo_to_b59": {"identity": [], "orientation": []}}
    for i in range(a.n_boot):
        cols = rng.choice(B.shape[1], n, replace=False)
        rdm_b59 = build_rdm(B[:, cols])
        for key, (ra, rb) in {"b59_to_lupo": (rdm_b59, rdm_l),
                              "lupo_to_b59": (rdm_l, rdm_b59)}.items():
            r = run_tasks(ra, rb, person, orient)
            for t in ("identity", "orientation"):
                boot[key][t].append(r[t]["acc"])
        if (i + 1) % 100 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}")
    res["bootstrap_59"] = {"n_iterations": a.n_boot,
                           **{k: {t: summarize(v) for t, v in d.items()} for k, d in boot.items()}}
    for k, d in res["bootstrap_59"].items():
        if k == "n_iterations":
            continue
        for t, s in d.items():
            print(f"{k:12s} {t:11s} {s['mean']*100:5.1f}% +/- {s['sd']*100:.1f} "
                  f"[{s['ci95'][0]*100:.1f}, {s['ci95'][1]*100:.1f}]")

    with open(os.path.join(a.out, "cross_monkey_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
