# -*- coding: utf-8 -*-
"""
VERA · сборка пайплайна.

verify(answer, context) — режет ответ на атомы, для каждого считает вектор
признаков относительно контекста и выносит вердикт «обоснован / нет».
ask(prompt, context) — генерирует ответ локальной моделью и верифицирует его
против контекста; при доле необоснованных атомов выше порога — честный отказ.

Контекст — это то, чему ответ должен быть верен (retrieved-документы, источник,
grounding). Если контекст не передан, ask использует сам prompt.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import spacy

from .atomizer import ClaimAtomizer, Atom
from .scorer import LlamaScorer, ContrastiveScorer
from .classifier import AtomClassifier


@dataclass
class VerifyResult:
    answer: str
    atoms: list[Atom]
    unsupported: list[Atom] = field(default_factory=list)

    @property
    def all_supported(self) -> bool:
        return not self.unsupported

    @property
    def unsupported_ratio(self) -> float:
        return len(self.unsupported) / max(len(self.atoms), 1)


class VERA:
    def __init__(self, model_path: str, classifier_path=None,
                 spacy_model: str = "ru_core_news_sm", n_threads: int = 4):
        self.nlp = spacy.load(spacy_model)
        self.scorer = LlamaScorer(model_path, n_threads=n_threads)
        self.contrastive = ContrastiveScorer(self.scorer, self.nlp)
        self.atomizer = ClaimAtomizer(self.nlp)
        self.clf = (AtomClassifier.load(classifier_path) if classifier_path
                    else AtomClassifier.load())

    # ---- верификация готового ответа против контекста ----
    def verify(self, answer: str, context: str) -> VerifyResult:
        atoms = self.atomizer.atomize(answer)
        for a in atoms:
            a.features = self.contrastive.features(a.text, context)
            a.verdict, p = self.clf.verify(a.features)
            a.features["p_supported"] = round(p, 3)
        unsupported = [a for a in atoms if not a.verdict]
        return VerifyResult(answer, atoms, unsupported)

    # ---- генерация + рефлексия + честный отказ ----
    def ask(self, prompt: str, context: str | None = None,
            abstain_ratio: float = 0.5, max_tokens: int = 256) -> dict:
        answer = self.scorer.generate(prompt, max_tokens=max_tokens)
        ctx = context if context is not None else prompt
        res = self.verify(answer, ctx)

        if res.all_supported:
            conf = "verified"
        elif res.unsupported_ratio > abstain_ratio:
            return {"answer": None, "confidence": "abstained",
                    "unsupported": [a.text for a in res.unsupported],
                    "atoms": res.atoms}
        else:
            conf = "partial"
        return {"answer": answer, "confidence": conf,
                "unsupported": [a.text for a in res.unsupported],
                "atoms": res.atoms}
