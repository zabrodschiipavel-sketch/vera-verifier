# -*- coding: utf-8 -*-
"""
Мини-бенчмарк атомайзера VERA на энциклопедическом корпусе.

Идеальную флексию мы не проверяем (синтаксический сплиттер её не гарантирует).
Меряем то, что реально нужно downstream-скореру:
  1. count_ok      — совпало ли число атомов с gold;
  2. alignment F1  — жадное сопоставление pred↔gold по лемма-Jaccard (порог);
  3. subj_cov      — доля gold-атомов, чей субъект (леммы) покрыт предсказанным;
  4. pred_cov      — доля gold-атомов, чей главный глагол-лемма покрыт.
Разбивка по категориям конструкций — чтобы видеть, где сплиттер сыпется.
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict

import spacy
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vera.atomizer import ClaimAtomizer

_DATA = __import__("pathlib").Path(__file__).resolve().parents[1] / "vera" / "data"
CORPUS = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else str(_DATA / "corpus_v2.json")
JACCARD_TH = 0.34
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "ADV"}

nlp = spacy.load("ru_core_news_sm")
az = ClaimAtomizer(nlp)


def content_lemmas(text: str) -> set[str]:
    return {t.lemma_.lower() for t in nlp(text)
            if t.pos_ in CONTENT_POS and not t.is_stop}


def main_verb_lemma(text: str) -> str | None:
    doc = nlp(text)
    for t in doc:
        if t.dep_ == "ROOT" and t.pos_ in ("VERB", "AUX"):
            return t.lemma_.lower()
    verbs = [t.lemma_.lower() for t in doc if t.pos_ == "VERB"]
    return verbs[0] if verbs else None


def subj_lemmas(text: str) -> set[str]:
    doc = nlp(text)
    out = set()
    for t in doc:
        if t.dep_ in ("nsubj", "nsubj:pass"):
            out |= {d.lemma_.lower() for d in t.subtree
                    if d.pos_ in ("NOUN", "PROPN", "ADJ")}
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def greedy_align(preds: list[set], golds: list[set]):
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            pairs.append((jaccard(p, g), i, j))
    pairs.sort(reverse=True)
    used_p, used_g, matched = set(), set(), []
    for sc, i, j in pairs:
        if sc < JACCARD_TH or i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); matched.append((i, j, sc))
    return matched


def main():
    corpus = json.load(open(CORPUS, encoding="utf-8"))
    by_cat = defaultdict(lambda: dict(n=0, count_ok=0, tp=0, fp=0, fn=0,
                                      subj_hit=0, pred_hit=0, gold=0))
    samples = []

    for ex in corpus:
        preds = az.atomize(ex["text"])
        pred_texts = [a.text for a in preds]
        pred_sets = [content_lemmas(t) for t in pred_texts]
        gold_sets = [content_lemmas(g) for g in ex["gold_atoms"]]

        matched = greedy_align(pred_sets, gold_sets)
        cat = ex["category"]
        c = by_cat[cat]
        c["n"] += 1
        c["gold"] += len(gold_sets)
        c["count_ok"] += int(len(pred_sets) == len(gold_sets))
        c["tp"] += len(matched)
        c["fp"] += len(pred_sets) - len(matched)
        c["fn"] += len(gold_sets) - len(matched)

        # покрытие субъекта/предиката по сопоставленным парам
        for i, j, _ in matched:
            g_subj = subj_lemmas(ex["gold_atoms"][j])
            p_lem = pred_sets[i]
            if not g_subj or g_subj & p_lem:
                c["subj_hit"] += 1
            g_verb = main_verb_lemma(ex["gold_atoms"][j])
            if g_verb and g_verb in p_lem:
                c["pred_hit"] += 1
            elif not g_verb:
                c["pred_hit"] += 1

        samples.append((ex["id"], ex["text"], ex["gold_atoms"], pred_texts,
                        len(matched), len(gold_sets)))

    # ---- отчёт ----
    print("=" * 78)
    print(f"{'category':<12} {'n':>2} {'cnt=':>5} {'P':>6} {'R':>6} "
          f"{'F1':>6} {'subj':>6} {'pred':>6}")
    print("-" * 78)
    tot = defaultdict(int)
    for cat in ["simple", "conj_pred", "conj_clause", "appos", "relcl",
                "participle", "advcl", "mixed"]:
        c = by_cat[cat]
        if not c["n"]:
            continue
        P = c["tp"] / (c["tp"] + c["fp"] or 1)
        R = c["tp"] / (c["tp"] + c["fn"] or 1)
        F1 = 2 * P * R / (P + R or 1)
        subj = c["subj_hit"] / (c["tp"] or 1)
        pred = c["pred_hit"] / (c["tp"] or 1)
        print(f"{cat:<12} {c['n']:>2} {c['count_ok']:>3}/{c['n']:<1} "
              f"{P:>6.2f} {R:>6.2f} {F1:>6.2f} {subj:>6.2f} {pred:>6.2f}")
        for k in ("n", "count_ok", "tp", "fp", "fn", "subj_hit", "pred_hit"):
            tot[k] += c[k]

    P = tot["tp"] / (tot["tp"] + tot["fp"] or 1)
    R = tot["tp"] / (tot["tp"] + tot["fn"] or 1)
    F1 = 2 * P * R / (P + R or 1)
    print("-" * 78)
    print(f"{'TOTAL':<12} {tot['n']:>2} {tot['count_ok']:>3}/{tot['n']:<1} "
          f"{P:>6.2f} {R:>6.2f} {F1:>6.2f} "
          f"{tot['subj_hit']/(tot['tp'] or 1):>6.2f} "
          f"{tot['pred_hit']/(tot['tp'] or 1):>6.2f}")

    if "-v" in sys.argv:
        print("\n" + "=" * 78 + "\nПОШТУЧНО:")
        for _id, text, gold, pred, m, ng in samples:
            flag = "OK " if (m == ng and len(pred) == ng) else "!! "
            print(f"\n{flag}[{_id}] {text}")
            print(f"    gold({len(gold)}): {gold}")
            print(f"    pred({len(pred)}): {pred}")


if __name__ == "__main__":
    main()
