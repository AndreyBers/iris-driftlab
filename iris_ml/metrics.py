"""Метрики классификации."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from .data import FEATURES, LABELS, TARGET


def metrics(y, pred, prob):
    y, pred, prob = np.asarray(y, int), np.asarray(pred, int), np.asarray(prob, float)
    if not len(y): return {'n': 0, 'accuracy': None, 'precision': None, 'recall': None, 'f1': None, 'roc_auc': None, 'confusion': None}
    auc = float(roc_auc_score(y, prob, multi_class='ovr', average='macro', labels=LABELS)) if set(y)==set(LABELS) else None
    return {'n':len(y), 'accuracy':float(accuracy_score(y,pred)),
            'precision':float(precision_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
            'recall':float(recall_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
            'f1':float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
            'roc_auc':auc, 'confusion':confusion_matrix(y,pred,labels=LABELS).tolist()}


def predictions(model, frame):
    x = frame[FEATURES]
    pred = np.asarray(model.predict(x), int)
    raw = model.predict_proba(x)
    classes = list(model.classes_)
    return pred, np.asarray(raw)[:, [classes.index(c) for c in LABELS]]


def evaluate(model, frame):
    p, prob = predictions(model, frame)
    return metrics(frame[TARGET], p, prob)
