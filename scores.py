"""Accuracy, F1 and the continual-learning measures (Equations 21-23)."""
import numpy as np
from sklearn.metrics import confusion_matrix


def classify_scores(y, pred, n):
    cm = confusion_matrix(y, pred, labels=range(n)).astype(float)
    tp, true, said = np.diag(cm), cm.sum(1), cm.sum(0)
    rec = np.divide(tp, true, out=np.full(n, np.nan), where=true > 0)
    prec = np.divide(tp, said, out=np.zeros(n), where=said > 0)
    f1 = np.divide(2 * tp, true + said, out=np.full(n, np.nan), where=(true > 0))
    return dict(accuracy=tp.sum() / cm.sum(), balanced_accuracy=np.nanmean(rec), macro_f1=np.nanmean(f1),
                weighted_f1=np.nansum(f1 * true) / true.sum(), recall=rec, precision=prec, f1=f1, confusion=cm)


def summarise(preds, y, n):
    """preds[stage][task] = predicted labels on that task's test set after that training stage."""
    T = len(y)
    s = [[classify_scores(y[k], preds[t][k], n) for k in range(T)] for t in range(len(preds))]
    out = dict(per_stage=s)
    for m in ("accuracy", "balanced_accuracy", "macro_f1"):
        a = np.array([[s[t][k][m] for k in range(T)] for t in range(len(s))])
        out["matrix_" + m] = a
        out["avg_" + m] = a[-1].mean()
        if len(s) == T:
            out["bwt_" + m] = np.mean([a[-1, t] - a[t, t] for t in range(T - 1)])
            # Chance level 1/C holds for balanced accuracy; for plain accuracy it is random guessing.
            out["fwt_" + m] = np.mean([a[t - 1, t] - 1 / n for t in range(1, T)])
    allp, ally = np.concatenate(preds[-1]), np.concatenate(y)
    out["pooled"] = classify_scores(ally, allp, n)
    return out
