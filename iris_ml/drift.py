"""Мониторинг распределений признаков."""
import numpy as np
from scipy.stats import ks_2samp
from .data import FEATURES


def psi(reference, current, bins=4):
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    if not len(ref) or not len(cur) or not np.isfinite(ref).all() or not np.isfinite(cur).all():
        raise ValueError('PSI requires nonempty finite data')
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins+1)[1:-1]))
    edges = np.r_[-np.inf, inner, np.inf]
    # Сглаживание счетчиков и нормализация долей.
    a = np.histogram(ref, edges)[0] + .5
    b = np.histogram(cur, edges)[0] + .5
    p, q = a/a.sum(), b/b.sum()
    return float(np.sum((q-p)*np.log(q/p)))


def drift(reference, current, threshold=.2):
    values = {f: psi(reference[f], current[f]) for f in FEATURES}
    # KS оценивает различия эмпирических распределений.
    ks = {}
    for feature in FEATURES:
        result = ks_2samp(reference[feature], current[feature], alternative='two-sided', method='auto')
        ks[feature] = {'statistic': float(result.statistic), 'p_value': float(result.pvalue)}
    maximum = max(values.values())
    return {'psi': values, 'ks': ks, 'max_psi': maximum, 'threshold': threshold,
            'trigger': maximum > threshold}
