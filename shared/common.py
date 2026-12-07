"""Shared paths, constants and metrics."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')
CLASSES = ['altair', 'deneb', 'hadar', 'naos', 'vega']
FG_COLS = ['area', 'flux', 'peak', 'centre_off', 'axis_ratio', 'r50', 'conc',
           'col_rg', 'col_gb', 'col_grad', 'asym', 'n_sources', 'g_mean', 'g_std', 'g_rb']


def load_train():
    df = pd.read_csv(os.path.join(ROOT, 'train.csv'))
    df['label'] = df.label.astype(str)
    folds = pd.read_csv(os.path.join(WORK, 'folds.csv'))
    return df.merge(folds, on='id')


def load_test():
    return pd.read_csv(os.path.join(ROOT, 'test.csv'))


def score_uk(y_true, y_pred, known):
    """Competition metric: U = F1 of 'unknown', K = macro F1 over the known classes."""
    y_true = np.asarray(y_true, dtype=object); y_pred = np.asarray(y_pred, dtype=object)

    def f1(c):
        t, p = y_true == c, y_pred == c
        tp = np.sum(t & p); d = t.sum() + p.sum()
        return 2 * tp / d if d else 0.0
    U = f1('unknown')
    K = float(np.mean([f1(c) for c in known]))
    return U, K, U * K


def percentile_calibrate(ref, x):
    """Map scores x to their empirical percentile among reference known-image scores (higher = more unusual)."""
    ref = np.sort(np.asarray(ref))
    return np.searchsorted(ref, x, side='right') / len(ref)
