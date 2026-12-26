"""Shared dataset paths and loaders for the paper experiments."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DS = os.environ.get(
    "CCS_DATASETS",
    os.path.join(REPO, "experiment", "Distributed JoinSize", "datasets"),
)

def int_col(path):
    """Parse a single-column integer file; falls back to string keys."""
    raw = open(path, "rb").read()
    a = np.fromstring(raw, dtype=np.int64, sep=" ")
    if len(a) == 0:
        s = np.array(raw.split(), dtype=object)
        k, c = np.unique(s, return_counts=True)
        return k, c
    k, c = np.unique(a, return_counts=True)
    return k, c

def freqs(path):
    """Parse a single-column integer file into the raw value array."""
    return np.fromstring(open(path, "rb").read(), dtype=np.int64, sep=" ")

def freq_of(k, c, U):
    """Expand (distinct-key, count) into a dense frequency vector over U keys."""
    f = np.zeros(U, dtype=np.int64)
    f[k] = c
    return f
