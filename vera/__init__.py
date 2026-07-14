# -*- coding: utf-8 -*-
"""
VERA — Verification via Entropy and Rescoring of Atoms.
Лёгкий верификатор для локальной маленькой LLM: режет ответ на атомарные
утверждения и проверяет каждое связкой «контрастивные логиты + символьная
сверка сущностей», отделяя обоснованное от галлюцинированного.
"""
from .pipeline import VERA, VerifyResult
from .atomizer import ClaimAtomizer, Atom
from .scorer import LlamaScorer, ContrastiveScorer
from .classifier import AtomClassifier
from .entity_match import ent_match_bound

__version__ = "0.1.0"
__all__ = [
    "VERA", "VerifyResult", "ClaimAtomizer", "Atom",
    "LlamaScorer", "ContrastiveScorer", "AtomClassifier", "ent_match_bound",
]
