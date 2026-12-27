import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


# Slash-separated log columns use this order. CSV and JSON keep distinct keys.
DISPLAY = {'ACC': ('ACC',), 'AUC': ('AUC', 'AUC_hard'),
           'F1': ('F1', 'F1_alt'), 'SPE': ('SPE',)}
METRICS = tuple(key for group in DISPLAY.values() for key in group)


def metrics(y_true, y_pred, p_positive):
    """Probability and hard-label ROC AUC, then macro-PR and per-class macro F1."""
    if set(y_true) != {0, 1} or not set(y_pred) <= {0, 1}:
        raise ValueError('Scoring requires both classes and binary predictions')
    p_positive = np.asarray(p_positive)
    if (p_positive.shape != (len(y_true),) or not np.isfinite(p_positive).all()
            or np.any((p_positive < 0) | (p_positive > 1))):
        raise ValueError('Expected one positive-class probability per subject')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = (tp / max(tp + fp, 1) + tn / max(tn + fn, 1)) / 2
    recall = (tp / (tp + fn) + tn / (tn + fp)) / 2
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'ACC': float(accuracy_score(y_true, y_pred)),
        'AUC': float(roc_auc_score(y_true, p_positive)),
        'AUC_hard': float(roc_auc_score(y_true, y_pred)),
        'F1': float(f1),
        'F1_alt': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'SPE': float(tn / (tn + fp)),
    }


def summarize(scores):
    result = {}
    for name in METRICS:
        values = [row[name] for row in scores]
        result[name] = {'mean': float(np.mean(values)), 'std': float(np.std(values))}
    return result
