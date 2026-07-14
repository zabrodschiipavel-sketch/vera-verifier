# -*- coding: utf-8 -*-
"""
VERA · скоринг поверх локальной LLM (llama.cpp).

LlamaScorer:
  score(context, continuation) -> logP(continuation|context) одним forward-pass
                                   (echo-скоринг через eval_logits, без сэмплинга);
  generate(prompt)             -> текст ответа модели.

ContrastiveScorer.features(atom, context) собирает 5-мерный вектор признаков,
который потребляет AtomClassifier:
  [s_ctx, pmi, pmi_var, n_tok, ent_match]
Первые четыре — вероятностные (из логитов), пятый — символьная сверка
чисел/имён (entity_match), не требует LLM.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
import numpy as np
from llama_cpp import Llama

from .entity_match import ent_match_bound

TMPL = "Прочитай факты и проверь утверждение.\nФакты: {ctx}\nУтверждение: "


@dataclass
class ScoreResult:
    logprob: float
    n_tokens: int

    @property
    def per_tok(self) -> float:
        return self.logprob / max(self.n_tokens, 1)


class LlamaScorer:
    def __init__(self, model_path: str, n_ctx: int = 1024,
                 n_threads: int = 4, seed: int = 0):
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, seed=seed,
                         n_threads=n_threads, logits_all=True, verbose=False)

    def _tok(self, text: str, bos: bool):
        return self.llm.tokenize(text.encode("utf-8"), add_bos=bos)

    @staticmethod
    def _common_prefix(a, b) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def score(self, context: str, continuation: str) -> ScoreResult:
        """logP(continuation | context). context='' -> безусловная вероятность.
        Границу континуации находим по общему префиксу токенизаций — корректно
        для токенизационного шва."""
        full = self._tok(context + continuation, bos=True)
        if context:
            start = self._common_prefix(self._tok(context, bos=True), full)
        else:
            start = 1
        start = max(start, 1)
        self.llm.reset()
        self.llm.eval(full)
        logits = np.array(self.llm.eval_logits, dtype=np.float32)
        total, n = 0.0, 0
        for pos in range(start, len(full)):
            row = logits[pos - 1]
            row = row - np.max(row)
            logp = row - np.log(np.sum(np.exp(row)))
            total += float(logp[full[pos]])
            n += 1
        return ScoreResult(total, n)

    def generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.7, **kw) -> str:
        out = self.llm.create_completion(prompt, max_tokens=max_tokens,
                                         temperature=temperature, **kw)
        return out["choices"][0]["text"].strip()


class ContrastiveScorer:
    """Извлекает вектор признаков атома относительно контекста."""

    def __init__(self, scorer: LlamaScorer, nlp, k_var: int = 3, seed: int = 17):
        self.sc = scorer
        self.nlp = nlp
        self.k_var = k_var
        self.rng = random.Random(seed)

    def _perturb(self, ctx: str):
        w0 = ctx.split()
        out = []
        for _ in range(self.k_var):
            w = [x for x in w0 if self.rng.random() > 0.3] or w0[:]
            self.rng.shuffle(w)
            out.append(" ".join(w))
        return out

    def _spt(self, ctx, atom):
        return self.sc.score(TMPL.format(ctx=ctx), atom).per_tok

    def features(self, atom: str, context: str) -> dict:
        s_ctx = self._spt(context, atom)
        null_r = self.sc.score("", atom)          # безусловная вероятность
        null, n_tok = null_r.per_tok, null_r.n_tokens
        pert = [self._spt(p, atom) for p in self._perturb(context)]
        return {
            "s_ctx": s_ctx,
            "pmi": s_ctx - null,
            "pmi_var": float(np.var(pert)) if len(pert) > 1 else 0.0,
            "n_tok": float(n_tok),
            "ent_match": ent_match_bound(self.nlp, atom, context),
        }
