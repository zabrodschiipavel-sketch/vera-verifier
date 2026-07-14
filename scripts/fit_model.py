# -*- coding: utf-8 -*-
"""Обучение финальной 5-признаковой модели на всех 304 атомах + сохранение
atom_classifier_v2.json (веса, стандартизация, порог решения на уровне EER)."""
import json
import sys
from pathlib import Path
import numpy as np
import spacy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vera.entity_match import ent_match_bound

DATA = Path(__file__).resolve().parents[1] / "vera" / "data"

nlp = spacy.load("ru_core_news_sm")


def eer(y, s):
    P, N = (y == 1).sum(), (y == 0).sum()
    best = (1.0, 0.0, 0.5)
    for th in np.unique(s):
        pred = s >= th
        fnr = np.sum((y == 1) & ~pred) / max(P, 1)
        fpr = np.sum((y == 0) & pred) / max(N, 1)
        if abs(fnr - fpr) < best[0]:
            best = (abs(fnr - fpr), th, (fnr + fpr) / 2)
    return best[1], best[2]


d = np.load(DATA / "features_hard_v2.npz", allow_pickle=True)
X4, y, meta = d["X"], d["y"], d["meta"]
names = list(d["feat_names"]) + ["ent_match"]
groups = np.array([m[0] for m in meta])
flat = {a["aid"]: a for a in json.load(open(DATA / "atoms_flat_v2.json", encoding="utf-8"))}
neg = {n["aid"]: n for n in json.load(open(DATA / "hard_negatives_v2.json", encoding="utf-8"))}

bnd = np.array([[ent_match_bound(nlp,
                 flat[m[0]]["true_atom"] if m[1] == "true" else neg[m[0]]["false_atom"],
                 flat[m[0]]["source"])] for m in meta])
X = np.hstack([X4, bnd])

# порог решения — из out-of-fold, чтобы не был оптимистичным
oof = np.zeros(len(y))
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    s0 = StandardScaler().fit(X[tr])
    c = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(s0.transform(X[tr]), y[tr])
    oof[te] = c.predict_proba(s0.transform(X[te]))[:, 1]
th_p, eer_v = eer(y, oof)
auc = roc_auc_score(y, oof)

scaler = StandardScaler().fit(X)
clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(scaler.transform(X), y)

model = {
    "features": names,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
    "decision_threshold_p": float(th_p),
    "trained_on": {"atoms": int(len(set(groups))), "instances": int(len(y))},
    "cv_metrics": {"auc": float(auc), "eer": float(eer_v)},
    "note": "P(supported); atom обоснован, если p >= decision_threshold_p",
}
json.dump(model, open(DATA / "atom_classifier_v2.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(f"saved atom_classifier_v2.json  AUC={auc:.3f} EER={eer_v:.1%} th_p={th_p:.3f}")
print("weights:", {n: round(w, 3) for n, w in zip(names, clf.coef_[0])})
