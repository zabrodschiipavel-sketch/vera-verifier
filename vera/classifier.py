# -*- coding: utf-8 -*-
"""
VERA · AtomClassifier — крошечная логистическая регрессия поверх вектора
признаков атома. Модель хранится в JSON (< 1 КБ): веса, параметры
стандартизации и порог решения на уровне EER.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

DEFAULT_MODEL = Path(__file__).parent / "data" / "atom_classifier_v2.json"


class AtomClassifier:
    def __init__(self, model: dict):
        self.features = model["features"]
        self.mean = model["mean"]
        self.scale = model["scale"]
        self.coef = model["coef"]
        self.intercept = model["intercept"]
        self.threshold = model.get("decision_threshold_p", 0.5)
        self.meta = {k: model[k] for k in ("cv_metrics", "trained_on")
                     if k in model}

    @classmethod
    def load(cls, path=DEFAULT_MODEL):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def predict_proba(self, feats: dict) -> float:
        z = self.intercept
        for name, m, s, w in zip(self.features, self.mean, self.scale, self.coef):
            z += w * ((feats[name] - m) / s)
        return 1.0 / (1.0 + math.exp(-z))

    def verify(self, feats: dict) -> tuple[bool, float]:
        p = self.predict_proba(feats)
        return p >= self.threshold, p
