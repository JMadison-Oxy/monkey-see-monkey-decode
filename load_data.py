"""
load_data.py
Load the Freiwald & Tsao (2010) face-views AM raster CSVs into per-monkey
population matrices.

Each CSV holds one neuron ("site"). Each row is one trial:
    site_info.monkey, site_info.region, labels.stimID, labels.person,
    labels.orientation, labels.orient_person_combo, time.1_2, ..., time.800_801
The 800 time columns are 1 ms spike bins (1 = spike) starting at stimulus onset.

For every (neuron, stimulus) pair we sum the spikes in a response window and
average across trials. Stimuli a neuron never responded to are filled with 0
(6 of the 193 neurons miss 1-5 stimuli).

Two windows are used, to reproduce the original analyses exactly:
  "cross"  bins time.100_101 .. time.400_401 (301 bins). Used by the
           cross-monkey, strict-transfer and neuron-dropping scripts.
  "within" bins time.100_101 .. time.399_400 (300 bins). Used by
           within_monkey.py, which was written first with this window.
The one-bin difference has no practical effect, but keeping both means every
number in the paper reproduces to the decimal. And, is representational of
the project's process.

Output (a dict, also cached as results/pop_<window>.npz):
    bert, lupo        float arrays, 200 stimuli x n_sites (134 and 59),
                      mean spike count per trial in the window
    person            int array (200,), identity 1-25 for stimulus IDs 1-200
    orient            str array (200,), one of 8 head orientations
    bert_ntrials, lupo_ntrials   trials per (stimulus, site)
    bert_sites, lupo_sites       site names, in column order

Usage as a script (builds the cache):
    python3 load_data.py --data <csv folder>
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

N_META_COLS = 6           # metadata columns before the spike bins
N_STIMULI = 200
MONKEYS = ("bert", "lupo")
WINDOWS = {               # (first bin index, one past the last) within the spike columns
    "cross": (99, 400),   # time.100_101 .. time.400_401
    "within": (99, 399),  # time.100_101 .. time.399_400
}


def _load_monkey(data_dir, monkey, meta, window):
    files = sorted(glob.glob(os.path.join(data_dir, f"raster_data_{monkey}_am_site*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No raster CSVs for '{monkey}' in {data_dir}. "
            "See data/README.md for where to download them.")
    lo, hi = (N_META_COLS + b for b in WINDOWS[window])
    columns, trial_counts, site_names = [], [], []
    for path in files:
        counts = defaultdict(list)
        with open(path, newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header
            for row in reader:
                sid = int(row[2])
                meta[sid] = (int(row[3]), row[4])
                counts[sid].append(sum(int(x) for x in row[lo:hi]))
        columns.append([np.mean(counts[s]) if s in counts else 0.0
                        for s in range(1, N_STIMULI + 1)])
        trial_counts.append([len(counts.get(s, [])) for s in range(1, N_STIMULI + 1)])
        site_names.append(os.path.basename(path)[:-4])
    return (np.array(columns, dtype=float).T,
            np.array(trial_counts).T,
            np.array(site_names))


def load_population(data_dir, out_dir="results", window="cross"):
    """Load (or read from cache) both monkeys' population matrices."""
    cache = os.path.join(out_dir, f"pop_{window}.npz") if out_dir else None
    if cache and os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=False))
    meta, out = {}, {}
    for m in MONKEYS:
        X, ntr, sites = _load_monkey(data_dir, m, meta, window)
        out[m], out[m + "_ntrials"], out[m + "_sites"] = X, ntr, sites
    out["person"] = np.array([meta[s][0] for s in range(1, N_STIMULI + 1)])
    out["orient"] = np.array([meta[s][1] for s in range(1, N_STIMULI + 1)])
    if cache:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(cache, **out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the population-matrix caches.")
    ap.add_argument("--data", required=True, help="folder with the 193 raster CSVs")
    ap.add_argument("--out", default="results", help="output folder")
    a = ap.parse_args()
    for w in WINDOWS:
        pop = load_population(a.data, a.out, window=w)
    for m in MONKEYS:
        print(f"{m}: {pop[m].shape[0]} stimuli x {pop[m].shape[1]} sites, "
              f"median trials per stimulus = {np.median(pop[m + '_ntrials']):.0f}")
