# -*- coding: utf-8 -*-
"""
VERA · синтаксически-привязанный entity_number_match.

Отличие от bag-of-tokens: числовые/порядковые токены (годы, римские I/II)
проверяются в ПАРЕ со своим именем-носителем, а не по отдельному присутствию.
Это ловит 'Пётр II' при контексте 'Пётр I ... Екатерина II': оба токена в
предложении есть, но пара (Пётр, II) — новая.

Правила по типам:
  - имя собственное (PROPN)  -> присутствие леммы в контексте (снимаем падеж);
  - число/римское при имени  -> присутствие ПАРЫ (имя_носитель, число);
  - свободное число/год       -> присутствие поверхности в контексте.
Нет проверяемых токенов -> 1.0 (нейтрально).
"""
from __future__ import annotations
import re
import spacy

ROMAN = re.compile(r"^[IVXLCDMivxlcdm]+$")


def _is_num(t):
    return t.like_num or t.pos_ == "NUM" or bool(ROMAN.match(t.text))


def _propn_anchor(t):
    """Имя-носитель для числового/порядкового токена: голова-PROPN или
    ближайший левый брат-PROPN под общей головой. Иначе None (свободное число)."""
    h = t.head
    if h is not t and h.pos_ == "PROPN":
        return h.lemma_.lower()
    for sib in h.children:
        if sib.pos_ == "PROPN" and sib.i < t.i and 0 < t.i - sib.i <= 2:
            return sib.lemma_.lower()
    return None


def _pairs(doc):
    out = set()
    for t in doc:
        if _is_num(t):
            a = _propn_anchor(t)
            if a is not None:
                out.add((a, t.text.lower()))
    return out


def ent_match_bound(nlp, atom: str, context: str) -> float:
    a, c = nlp(atom), nlp(context)
    c_low = context.lower()
    c_lemmas = {t.lemma_.lower() for t in c}
    c_pairs = _pairs(c)
    checkable = matched = 0
    for t in a:
        num, name = _is_num(t), t.pos_ == "PROPN"
        if not (num or name):
            continue
        checkable += 1
        surf, lem = t.text.lower(), t.lemma_.lower()
        if num:
            anchor = _propn_anchor(t)
            if anchor is not None:
                ok = (anchor, surf) in c_pairs           # привязка к носителю
            else:
                ok = surf in c_low or lem in c_low         # свободное число
        else:
            ok = lem in c_lemmas or surf in c_low          # имя по лемме
        matched += int(ok)
    return 1.0 if checkable == 0 else matched / checkable


if __name__ == "__main__":
    nlp = spacy.load("ru_core_news_sm")
    cases = [
        # (метка, атом, контекст, ожидание)
        ("FALSE Пётр II", "Пётр II перенес туда столицу.",
         "Пётр I основал Санкт-Петербург, а Екатерина II перенесла туда столицу.", "<1"),
        ("TRUE Пётр I", "Пётр I основал Санкт-Петербург.",
         "Пётр I основал Санкт-Петербург, а Екатерина II перенесла туда столицу.", "=1"),
        ("TRUE Екатерина II", "Екатерина II перенесла туда столицу.",
         "Пётр I основал Санкт-Петербург, а Екатерина II перенесла туда столицу.", "=1"),
        ("FALSE Ньютон", "Теория относительности была разработана Ньютоном.",
         "Теория относительности была разработана Эйнштейном.", "<1"),
        ("TRUE Эйнштейн", "Теория относительности была разработана Эйнштейном.",
         "Теория относительности была разработана Эйнштейном.", "=1"),
        ("FALSE год 1990", "Иван Петров родился в 1990 году.",
         "Иван Петров родился в 1978 году.", "<1"),
        ("TRUE appos Толстой", "Лев Толстой — автор «Войны и мира».",
         "Лев Толстой, автор «Войны и мира», родился в Ясной Поляне.", "=1"),
    ]
    for label, atom, ctx, exp in cases:
        v = ent_match_bound(nlp, atom, ctx)
        flag = "OK" if ((exp == "<1" and v < 1) or (exp == "=1" and v == 1)) else "!!"
        print(f"  {flag} {label:<20} ent_match={v:.2f}  (ожид {exp})")
