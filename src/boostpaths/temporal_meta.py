"""038. Predict absolute test-to-holdout deterioration from pre-test diagnostics."""
from collections import defaultdict

import numpy as np

from . import temporal_core as c
from .temporal_inference import stats

AUGMENT = {"base": (), "C": ("C",), "A": ("A",), "both": ("C","A"),
           "relative": ("relative",), "Cpi": ("Cpi",)}
NUMERIC = ("leaves","energy","train","validation","train_auc","validation_auc")


def predict_fold(X, y, mask):
    """Fit on the complement of the held-out mask. Leave the intercept unpenalized."""
    train = X[~mask]
    response = y[~mask]
    sd = train.std(axis=0)
    keep = sd >= 1e-12
    features = (X[:,keep] - train[:,keep].mean(axis=0))/sd[keep]
    a = features[~mask]
    center = response.mean()
    coef = np.linalg.solve(a.T@a + np.eye(a.shape[1]), a.T@(response-center))
    return np.maximum(0., center+features[mask]@coef)


def dataset(data, horizon):
    identifiers, numeric, targets = [], [], []
    for (w,r,h), groups in data.items():
        if h != horizon:
            continue
        for method, candidates in groups.items():
            for j, v in enumerate(candidates):
                identifiers.append((w,r,method,j))
                numeric.append({**{k:float(w == k) for k in c.WORLDS},
                                **{k:float(method == k) for k in c.PROFILES},
                                **{k:v[k] for k in (*NUMERIC, "C", "A", "relative", "Cpi")}})
                targets.append(v["absolute"])
    return identifiers, numeric, np.array(targets)


def prediction(stage, data):
    rows = []
    summary = {}
    for h in c.OUTCOMES[stage]:
        ids, features, y = dataset(data, h)
        folds = np.array([r%6 for w,r,m,j in ids])
        predictions = {}
        scores = {}
        errors = {}
        for label, extra in AUGMENT.items():
            X = np.array([[v[k] for k in (*c.WORLDS,*c.PROFILES,*NUMERIC,*extra)] for v in features])
            z = np.full(len(ids), np.nan)
            for i in range(6):
                mask = folds == i
                z[mask] = predict_fold(X,y,mask)
            if not np.isfinite(z).all():
                raise ValueError("Incomplete held-out predictions")
            predictions[label] = z
            sq = (z-y)**2
            scores[label] = dict(mse=sq.mean(), rmse=np.sqrt(sq.mean()), mae=abs(z-y).mean())
            values = defaultdict(list)
            for (w,r,m,j), e in zip(ids,sq,strict=True):
                values[(w,r)].append(e)
            errors[label] = {k:np.mean(v) for k,v in values.items()}
        for a,b in (("A","C"), ("C","base"), ("A","base"), ("both","base"),
                    ("relative","base"),("Cpi","base")):
            scores[a+"_minus_"+b] = stats(stage,{k:v-errors[b][k] for k,v in errors[a].items()})
        summary[h] = scores
        for i,(w,r,m,j) in enumerate(ids):
            rows.append(dict(world=w,rep=r,method=m,start=j,horizon=h,fold=folds[i],target=y[i],
                             **{k:v[i] for k,v in predictions.items()}))
    return (dict(primary=summary["x15"]["A_minus_C"], contrasts=summary),
            {"predictions.csv.gz":c.packed(rows)})
