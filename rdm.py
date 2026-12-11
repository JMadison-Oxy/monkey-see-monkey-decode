"""
rdm.py
Representational dissimilarity matrices (Kriegeskorte et al., 2008).

Each neuron (column) is z-scored across stimuli so high-firing neurons do not
dominate, then D[i, j] = 1 - Pearson r between the population vectors for
stimuli i and j. The result is always n_stimuli x n_stimuli, whatever the
number of neurons, which is what lets two monkeys share one feature space.
"""
import numpy as np
from scipy.spatial.distance import pdist, squareform


def build_rdm(pop):
    """pop: (n_stimuli, n_sites) array -> (n_stimuli, n_stimuli) RDM."""
    z = (pop - pop.mean(axis=0, keepdims=True)) / (pop.std(axis=0, keepdims=True) + 1e-8)
    rdm = squareform(pdist(z, metric="correlation"))
    return np.nan_to_num(rdm, nan=0.0)  # zero-variance rows (tiny n_sites) -> 0


def subset(rdm, rows, cols=None):
    """Select rows (and columns; defaults to the same set) of an RDM."""
    cols = rows if cols is None else cols
    return rdm[np.ix_(rows, cols)]
