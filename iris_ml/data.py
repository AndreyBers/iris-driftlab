"""Данные Iris и подготовка выборок."""
import hashlib
import math
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

FEATURES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
LABELS = [0, 1, 2]
SPECIES = ['setosa', 'versicolor', 'virginica']
SEED = 42
TARGET = 'species'


def data_splits():
    # Разделяем данные на четыре непересекающиеся выборки.
    d = load_iris()
    df = pd.DataFrame(d.data, columns=FEATURES)
    df[TARGET] = d.target
    rest, ab = train_test_split(df, test_size=30, stratify=df[TARGET], random_state=SEED)
    rest, val = train_test_split(rest, test_size=24, stratify=rest[TARGET], random_state=SEED)
    ref, new = train_test_split(rest, test_size=48, stratify=rest[TARGET], random_state=SEED)
    return {'reference': ref.sort_index(), 'new': new.sort_index(),
            'validation': val.sort_index(), 'ab': ab.sort_index()}


def shifted(df, strength):
    """Изменение значений признаков с сохранением меток."""
    if not math.isfinite(strength) or not 0 <= strength <= 1.5:
        raise ValueError('strength must be between 0 and 1.5')
    out = df.copy()
    out[FEATURES] = out[FEATURES] + np.array([0.75, 0.30, 1.2, 0.45]) * strength
    return out


def batch_id(df):
    # Хеш позволяет распознать уже обработанный пакет.
    return hashlib.sha256(df.to_csv(index=True, float_format='%.10f').encode()).hexdigest()[:16]


def validate_features(features):
    if not isinstance(features, dict) or set(features) != set(FEATURES):
        raise ValueError('expected exactly: '+', '.join(FEATURES))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in features.values()):
        raise ValueError('features must be finite positive numbers')
    return pd.DataFrame([{f: float(features[f]) for f in FEATURES}])
