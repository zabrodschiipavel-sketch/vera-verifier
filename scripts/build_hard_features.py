# -*- coding: utf-8 -*-
"""
VERA · признаки для negatives-hard.

Контекст = исходное предложение (в нём записан истинный факт). На одном и том же
контексте:
  позитив = истинный атом    -> label 1
  негатив = ложный атом       -> label 0  (минимальная правка: число/имя/объект/предикат)

Это НАСТОЯЩИЙ тест верификатора: тема и субъект совпадают, различается только
истинность. Признаки те же, что у лёгкого набора, — чтобы сравнение было честным.
Результат -> features_hard.npz.
"""
from __future__ import annotations
import json, random, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vera.scorer import LlamaScorer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vera" / "data"
MODEL = str(ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf")
TMPL = "Прочитай факты и проверь утверждение.\nФакты: {ctx}\nУтверждение: "
K_VAR, SEED = 3, 23


def perturb(ctx, k, rng):
    w0 = ctx.split()
    out = []
    for _ in range(k):
        w = [x for x in w0 if rng.random() > 0.3] or w0[:]
        rng.shuffle(w)
        out.append(" ".join(w))
    return out


def spt(sc, ctx, atom):
    r = sc.score(TMPL.format(ctx=ctx), atom)
    return r.logprob / max(r.n_tokens, 1), r.n_tokens


def feats(sc, atom, ctx, rng):
    r0 = sc.score("", atom)
    null_pt = r0.logprob / max(r0.n_tokens, 1)
    s_ctx, n = spt(sc, ctx, atom)
    pmi = s_ctx - null_pt
    pert = [spt(sc, p, atom)[0] for p in perturb(ctx, K_VAR, rng)]
    return [s_ctx, pmi, float(np.var(pert)), float(n)]


def main():
    flat = json.load(open(DATA / "atoms_flat_v2.json", encoding="utf-8"))
    neg = {n["aid"]: n for n in json.load(open(DATA / "hard_negatives_v2.json", encoding="utf-8"))}
    sc = LlamaScorer(MODEL)
    rng = random.Random(SEED)

    X, y, meta = [], [], []
    for i, a in enumerate(flat):
        ctx = a["source"]
        X.append(feats(sc, a["true_atom"], ctx, rng)); y.append(1)
        meta.append((a["aid"], "true", "-"))
        X.append(feats(sc, neg[a["aid"]]["false_atom"], ctx, rng)); y.append(0)
        meta.append((a["aid"], "false", neg[a["aid"]]["edit_type"]))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(flat)}", flush=True)

    np.savez(DATA / "features_hard_v2.npz", X=np.array(X, float), y=np.array(y, int),
             feat_names=np.array(["s_ctx", "pmi", "pmi_var", "n_tok"]),
             meta=np.array(meta, dtype=object))
    print(f"Готово: {len(y)} инстансов ({int(np.sum(y))} поз / {int(len(y)-np.sum(y))} нег)")


if __name__ == "__main__":
    main()
