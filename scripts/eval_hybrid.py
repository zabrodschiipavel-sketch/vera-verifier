# -*- coding: utf-8 -*-
"""
VERA · финальная оценка гибрида на расширенном корпусе (304 атома).
Даёт бутстрэп-CI на AUC/EER (ради чего и расширяли корпус), разбивку по
типу правки и по домену (enc/tech). ent_match — синтаксически-привязанный.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import defaultdict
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
RNG = np.random.default_rng(7)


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


def oof_predict(X, y, groups):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        s0 = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(s0.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(s0.transform(X[te]))[:, 1]
    return oof


def bootstrap_ci(y, oof, groups, n=1000):
    """CI по бутстрэпу групп-атомов (пересемплируем атомы с возвращением)."""
    uniq = np.array(sorted(set(groups)))
    g2idx = {g: np.where(groups == g)[0] for g in uniq}
    aucs, eers = [], []
    for _ in range(n):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2idx[g] for g in pick])
        yy, ss = y[idx], oof[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        aucs.append(roc_auc_score(yy, ss))
        eers.append(eer(yy, ss)[1])
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return q(aucs), q(eers)


def main():
    d = np.load(DATA / "features_hard_v2.npz", allow_pickle=True)
    X4, y, meta = d["X"], d["y"], d["meta"]
    groups = np.array([m[0] for m in meta])
    flat = {a["aid"]: a for a in json.load(open(DATA / "atoms_flat_v2.json", encoding="utf-8"))}
    neg = {n["aid"]: n for n in json.load(open(DATA / "hard_negatives_v2.json", encoding="utf-8"))}
    corp = {x["id"]: x["domain"] for x in json.load(open(DATA / "corpus_v2.json", encoding="utf-8"))}
    domain = np.array([corp[m[0].split("#")[0]] for m in meta])

    bnd = np.array([[ent_match_bound(nlp,
                     flat[m[0]]["true_atom"] if m[1] == "true" else neg[m[0]]["false_atom"],
                     flat[m[0]]["source"])] for m in meta])
    X5 = np.hstack([X4, bnd])

    print(f"Инстансов: {len(y)} | атомов: {len(set(groups))} "
          f"| enc={np.sum(domain=='enc')} tech={np.sum(domain=='tech')}")

    oof4 = oof_predict(X4, y, groups)
    oof5 = oof_predict(X5, y, groups)
    for tag, oof in [("4 логит-признака", oof4), ("+ ent_match ПРИВЯЗАННЫЙ", oof5)]:
        auc = roc_auc_score(y, oof); th, e = eer(y, oof)
        (al, ah), (el, eh) = bootstrap_ci(y, oof, groups)
        print(f"\n[{tag}]")
        print(f"  AUC = {auc:.3f}  (95% CI {al:.3f}–{ah:.3f})")
        print(f"  EER = {e:.1%}  (95% CI {el:.1%}–{eh:.1%})")

    # разбивка пропусков негативов по типу правки (5-призн.)
    th5 = eer(y, oof5)[0]        # [0] = порог, [1] = само значение EER
    pred_pos = oof5 >= th5
    by = defaultdict(lambda: [0, 0])
    for i, m in enumerate(meta):
        if m[1] == "false":
            by[m[2]][1] += 1
            by[m[2]][0] += int(pred_pos[i])
    print("\nПропуски негативов по типу правки (5 призн.):")
    for et, (miss, tot) in sorted(by.items(), key=lambda t: -t[1][1]):
        print(f"  {et:<10} {miss}/{tot}  ({miss/tot:.0%})")

    # разбивка по домену: AUC отдельно
    print("\nПо домену (5 призн.):")
    for dm in ["enc", "tech"]:
        mask = domain == dm
        auc = roc_auc_score(y[mask], oof5[mask])
        _, e = eer(y[mask], oof5[mask])
        print(f"  {dm:<5} AUC={auc:.3f}  EER={e:.1%}  (инстансов {mask.sum()})")


if __name__ == "__main__":
    main()
