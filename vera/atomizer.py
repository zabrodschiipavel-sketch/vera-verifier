# -*- coding: utf-8 -*-
"""
VERA · ClaimAtomizer — синтаксическое дробление ответа на атомарные утверждения.

Работает на дереве зависимостей spaCy (UD-метки), без обращения к LLM:
детерминированно, дёшево, воспроизводимо. Каждый атом получает:
  - text        : реконструированная поверхностная форма с разрешённым субъектом
  - char_span   : (start, end) в исходном предложении (для точечного ремонта)
  - kind        : какая конструкция породила атом (main/conj/appos/relcl/...)
  - head_i      : индекс вершины-предиката (для отладки)

Контракт: атомайзер НЕ занимается морфологическим согласованием. Он выделяет
клаузу и «пришивает» к ней субъект. Поверхность пригодна для скоринга
(logP(atom|context)) и для лемматического матчинга; идеальная флексия не цель.
"""
from __future__ import annotations
from dataclasses import dataclass, field


REL_PRON = {"который", "которая", "которое", "которые"}
# метки, чьи поддеревья образуют самостоятельную клаузу-атом
CLAUSE_DEPS = {"conj", "acl:relcl", "acl", "advcl", "ccomp", "parataxis"}
SUBJ_DEPS = {"nsubj", "nsubj:pass"}
# что тянем в поверхность субъектной именной группы
SUBJ_MODS = {"amod", "flat", "flat:name", "flat:foreign", "nummod",
             "nummod:gov", "det", "nmod", "case", "compound"}
DROP_LEAD = {"cc", "mark", "punct"}   # что срезаем в начале клаузы


@dataclass
class Atom:
    text: str
    char_span: tuple[int, int]
    kind: str = "main"
    head_i: int = -1
    features: dict = field(default_factory=dict)
    verdict: bool | None = None

    def __repr__(self) -> str:
        return f"Atom[{self.kind}] {self.text!r}"


class ClaimAtomizer:
    def __init__(self, nlp):
        self.nlp = nlp

    # -- публичный вход ------------------------------------------------
    def atomize(self, answer: str) -> list[Atom]:
        atoms: list[Atom] = []
        for sent in self.nlp(answer).sents:
            atoms.extend(self._split_clauses(sent))
        return atoms

    # -- ядро: разбор одного предложения ------------------------------
    def _split_clauses(self, sent) -> list[Atom]:
        heads = self._clause_heads(sent)        # список (token, kind)
        head_set = {t.i for t, _ in heads}
        owner = self._assign_ownership(sent, head_set)

        atoms: list[Atom] = []
        for tok, kind in heads:
            owned = [t for t in sent if owner.get(t.i) == tok.i]
            if not owned:
                continue
            surface, span = self._render(tok, kind, owned, sent)
            if surface:
                atoms.append(Atom(text=surface, char_span=span,
                                  kind=kind, head_i=tok.i))
        return atoms or [Atom(text=sent.text.strip(),
                              char_span=(sent.start_char, sent.end_char),
                              kind="fallback", head_i=sent.root.i)]

    # -- 1. поиск вершин клауз ----------------------------------------
    def _clause_heads(self, sent) -> list[tuple]:
        heads = [(sent.root, "main")]
        for t in sent:
            if t is sent.root:
                continue
            dep = t.dep_
            if dep == "conj" and t.head.pos_ in ("VERB", "AUX") and (
                    t.pos_ in ("VERB", "AUX", "ADJ")
                    or any(c.dep_ in SUBJ_DEPS for c in t.children)):
                # предикат-конъюнкт: свой субъект → отдельная клауза,
                # иначе общий субъект (conj_pred). Условие с nsubj ловит
                # глаголы, ошибочно помеченные парсером как NOUN.
                heads.append((t, "conj"))
            elif dep == "conj" and t.pos_ in ("NOUN", "PROPN"):
                has_cc = any(c.dep_ == "cc" for c in t.children)
                if any(c.dep_ in SUBJ_DEPS for c in t.children):
                    heads.append((t, "conj"))          # клауза, несмотря на NOUN
                elif not has_cc and t.head.pos_ in ("NOUN", "PROPN") \
                        and self._is_predication_appos(t):
                    # именной conj без союза, отделённый запятой = аппозиция
                    heads.append((t, "appos"))
                elif has_cc and not self._in_quotes(sent, t.i) \
                        and self._governing_verb(t) is not None:
                    # сочинение аргументов при общем глаголе:
                    # «изобрёл двигатель и трансформатор» → распределяем глагол
                    heads.append((t, "argconj"))
            elif dep == "acl:relcl":
                heads.append((t, "relcl"))
            elif dep == "acl":
                heads.append((t, "participle"))
            elif dep == "advcl":
                heads.append((t, "advcl"))
            elif dep == "appos" and self._is_predication_appos(t):
                heads.append((t, "appos"))
        return heads

    def _governing_verb(self, tok):
        """Ближайший управляющий глагол вверх по дереву (для сочинения
        аргументов: объект → его глагол)."""
        cur, seen = tok.head, 0
        while cur is not None and seen < 6:
            if cur.pos_ in ("VERB", "AUX"):
                return cur
            if cur.head is cur:
                break
            cur, seen = cur.head, seen + 1
        return None

    def _verb_subject(self, verb):
        if verb is None:
            return None
        for c in verb.children:
            if c.dep_ in SUBJ_DEPS:
                return c
        return self._climb_subject(verb)

    def _in_quotes(self, sent, i) -> bool:
        """Токен i внутри «…» (чтобы не рвать союз в названии
        типа «Ромео и Джульетта»)."""
        depth = 0
        for t in sent:
            if t.i > i:
                break
            if t.text == "«":
                depth += 1
            elif t.text == "»":
                depth = max(0, depth - 1)
        return depth > 0

    def _is_predication_appos(self, tok) -> bool:
        """Аппозиция-предикация ('X, автор Y, ...') vs часть имени
        ('Пётр I', 'Михаил Лермонтов'). Признак — запятая на левой границе
        (spaCy втягивает ведущую запятую в поддерево аппозиции)."""
        le = tok.left_edge
        if le.is_punct and le.text == ",":
            return True
        return le.i > 0 and tok.doc[le.i - 1].text == ","

    # -- 2. распределение токенов по ближайшей вершине-клаузе ----------
    def _assign_ownership(self, sent, head_set) -> dict[int, int]:
        owner: dict[int, int] = {}
        for t in sent:
            cur = t
            # поднимаемся к ближайшему предку-вершине (или себе)
            while cur.i not in head_set and cur.head is not cur \
                    and cur.head.i >= sent.start and cur.head is not cur.sent.root.head:
                if cur.head is cur:
                    break
                cur = cur.head
            owner[t.i] = cur.i if cur.i in head_set else sent.root.i
        return owner

    # -- 3. сборка поверхности клаузы ----------------------------------
    def _render(self, head, kind, owned, sent):
        toks = [t for t in owned if not t.is_space]
        # срезаем ведущие служебные токены и относительное местоимение
        toks = [t for t in toks if not (t.lemma_ in REL_PRON)]
        while toks and (toks[0].dep_ in DROP_LEAD):
            toks.pop(0)
        while toks and toks[-1].is_punct:
            toks.pop()
        if not toks:
            return "", (head.idx, head.idx + len(head.text))

        body = self._detok(toks)
        span = (toks[0].idx, toks[-1].idx + len(toks[-1].text))

        subj = self._resolve_subject(head, kind, owned)
        if kind == "argconj":
            # распределяем общий глагол: субъект + глагол + сочинённый аргумент
            verb = self._governing_verb(head)
            vsubj = self._subject_phrase(self._verb_subject(verb))
            vtext = verb.text if verb is not None else ""
            return f"{vsubj} {vtext} {body}".strip(), span
        if kind == "appos":
            anchor = self._subject_phrase(head.head)
            return f"{anchor} — {body}".strip(), span
        if subj and not self._has_overt_subject(owned):
            return f"{subj} {body}".strip(), span
        return body, span

    def _has_overt_subject(self, owned) -> bool:
        # относительное местоимение ('который') не считаем субъектом:
        # для relcl субъектом должен стать антецедент
        return any(t.dep_ in SUBJ_DEPS and t.lemma_ not in REL_PRON
                   for t in owned)

    def _resolve_subject(self, head, kind, owned) -> str:
        if self._has_overt_subject(owned):
            return ""
        if kind in ("conj",):
            return self._subject_phrase(self._climb_subject(head))
        if kind in ("relcl", "participle"):
            return self._subject_phrase(head.head)      # антецедент
        if kind == "advcl":
            return self._subject_phrase(self._climb_subject(head))
        if kind == "main":
            return ""
        return ""

    def _climb_subject(self, tok):
        """Ищем субъект вверх по цепочке голов (для общего субъекта)."""
        cur = tok.head
        seen = 0
        while cur is not None and seen < 8:
            for c in cur.children:
                if c.dep_ in SUBJ_DEPS:
                    return c
            if cur.head is cur:
                break
            cur = cur.head
            seen += 1
        return None

    def _subject_phrase(self, subj) -> str:
        if subj is None:
            return ""
        keep = {subj.i: subj}
        for c in subj.children:
            # именная часть имени: appos/flat из PROPN («Иван» + «Петров»)
            name_part = c.pos_ == "PROPN" and c.dep_ in ("appos", "flat",
                                                         "flat:name", "conj")
            if (c.dep_ in SUBJ_MODS or name_part) and not c.is_punct:
                for d in c.subtree:
                    if d.dep_ in SUBJ_MODS or d.pos_ == "PROPN" or d is c:
                        keep[d.i] = d
        ordered = [keep[i] for i in sorted(keep)]
        return self._detok(ordered)

    @staticmethod
    def _detok(toks) -> str:
        out = ""
        for t in toks:
            if out and not t.is_punct and not out.endswith(("«", "(", "—", " ")):
                out += " "
            out += t.text
        return out.strip()


if __name__ == "__main__":
    import spacy
    az = ClaimAtomizer(spacy.load("ru_core_news_sm"))
    demo = "Иван Петров, родившийся в 1978 году, основал компанию в 2000 и стал миллионером."
    for a in az.atomize(demo):
        print(a)
