from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

try:
    from nltk.corpus import wordnet as _wn
    _wn.synsets("dog")
except Exception:
    _wn = None

_WARNED_WORDNET = False
_WARNED_NAMES = False


def _ensure_wordnet():
    global _WARNED_WORDNET
    if _wn is None and not _WARNED_WORDNET:
        _WARNED_WORDNET = True
        warnings.warn(
            "NLTK 'wordnet' corpus is not available; lexical noun/person concepts will return zeros. "
            "Install nltk and run: python -c \"import nltk; nltk.download('wordnet')\"",
            RuntimeWarning,
            stacklevel=3,
        )
    return _wn


_CLAUSE_MARKERS = {"that", "who", "which", "whom"}
_SENTENCE_END = {".", "!", "?"}


_PLURAL_LEMMAS = {"people", "police", "cattle", "clergy", "personnel"}


@lru_cache(maxsize=None)
def _noun_number_word(tok: str) -> int:
    wn = _ensure_wordnet()
    if wn is None or not tok or not tok.startswith(" "):
        return 0
    w = tok.strip()
    if not w.isalpha() or not w.islower() or len(w) < 2:
        return 0
    base = wn.morphy(w, wn.NOUN)
    if base is None or not wn.synsets(base, pos=wn.NOUN):
        return 0
    return 1 if base != w or w in _PLURAL_LEMMAS else -1


def _merge_word(tokens, k: int) -> str:
    if k < 0 or k >= len(tokens) or not tokens[k]:
        return ""
    return "".join(tokens[k:_word_end(tokens, k) + 1])


def _noun_number(tok, k: int | None = None) -> int:
    if k is not None:
        return _noun_number_word(_merge_word(tok, k))
    if not isinstance(tok, str):
        return 0
    return _noun_number_word(tok)


_noun_number.cache_clear = _noun_number_word.cache_clear


def _is_noun(tok, k: int | None = None) -> bool:
    return _noun_number(tok, k) != 0


_DETERMINERS = {"The", "A", "An", "This", "That", "These", "Those", "Some", "Many", "Most", "Every", "Each", "All",
                "No", "Few", "Several", "Even", "Only", "Who", "What", "Which", "Whom", "It", "There"}


_BOS_TOKENS = {"<|endoftext|>", "<|begin_of_text|>", "<|end_of_text|>", "<s>", "</s>"}


def _first(tokens):
    return 1 if tokens and tokens[0] in _BOS_TOKENS else 0


def _is_name(tokens, k):
    if k < 0 or k >= len(tokens) or not tokens[k]:
        return False
    w = tokens[k].strip()
    starts_word = (tokens[k].startswith(" ") or k == _first(tokens)
                   or (k > 0 and tokens[k - 1].strip() in _SENTENCE_END))
    return starts_word and w[:1].isupper() and w.isalpha() and w not in _DETERMINERS


def _word_end(tokens, k):
    if k < 0 or k >= len(tokens) or not tokens[k].strip().isalpha():
        return k
    while k + 1 < len(tokens) and tokens[k + 1][:1].isalpha():
        k += 1
    return k


def _word_start(tokens, k):
    while k > _first(tokens) and tokens[k][:1].isalpha() and tokens[k - 1].strip().isalpha():
        k -= 1
    return k


def _is_nominal(tokens, k):
    return _is_noun(tokens, k) or _is_name(tokens, k)


def _sentence_start(tokens, i):
    f = _first(tokens)
    for k in range(i, f, -1):
        if tokens[k - 1].strip() in _SENTENCE_END:
            return k
    return f


def _clause_subject(tokens, i, embedded=True):
    s = _sentence_start(tokens, i)
    main = next((e for k in range(s, i + 1) if _is_nominal(tokens, k) and (e := _word_end(tokens, k)) <= i), None)
    if not embedded:
        return main
    for r in range(i, s - 1, -1):
        if tokens[r].strip().lower() in _CLAUSE_MARKERS:
            emb = next((e for k in range(r + 1, i + 1)
                        if _is_nominal(tokens, k) and (e := _word_end(tokens, k)) <= i), None)
            if emb is not None and emb == i:
                return emb
            break
    return main


def _noun_spans(tokens):
    out = []
    for s, e in _words(tokens):
        n = _noun_number_word("".join(tokens[s:e + 1]))
        if n:
            out.append((s, e, n))
    return out


def plural_noun(ctx, token="last"):
    return _mark(ctx.T, [(s, e) for s, e, n in _noun_spans(ctx.tokens) if n > 0], token)


def singular_noun(ctx, token="last"):
    return _mark(ctx.T, [(s, e) for s, e, n in _noun_spans(ctx.tokens) if n < 0], token)


def controller_number(ctx, number="plural"):
    toks = ctx.tokens
    out = np.zeros(ctx.T)
    for i in range(_first(toks), ctx.T):
        k = _clause_subject(toks, i, embedded=True)
        if k is None:
            continue
        n = _noun_number(toks, _word_start(toks, k))
        out[i] = 1.0 if (n > 0 if number == "plural" else n < 0) else 0.0
    return out


def determiner_number(ctx, number="plural"):
    toks = ctx.tokens
    out = np.zeros(ctx.T)
    for k, t in enumerate(toks):
        w = t.strip().lower()
        if number == "plural" and w in ("these", "those"):
            out[k] = 1.0
        elif number != "plural" and (w == "this" or (w == "that" and k + 1 < ctx.T and _is_noun(toks, k + 1))):
            out[k] = 1.0
    return out


def irregular_plural_noun(ctx, token="last"):
    spans = [(s, e) for s, e, n in _noun_spans(ctx.tokens)
             if n > 0 and not "".join(ctx.tokens[s:e + 1]).strip().endswith("s")]
    return _mark(ctx.T, spans, token)


def _words(tokens):
    k, out = _first(tokens), []
    while k < len(tokens):
        e = _word_end(tokens, k)
        out.append((k, e))
        k = e + 1
    return out


def _mark(T, spans, token):
    v = np.zeros(T)
    for s, e in spans:
        v[{"last": [e], "first": [s]}.get(token, list(range(s, e + 1)))] = 1.0
    return v


_FEMALE_NOUNS = {"woman", "women", "girl", "girls", "mother", "mothers", "aunt", "aunts", "sister", "sisters",
                 "daughter", "daughters", "wife", "wives", "queen", "queens", "lady", "ladies", "actress", "actresses",
                 "waitress", "waitresses", "niece", "nieces", "grandmother", "grandmothers", "princess", "bride"}
_MALE_NOUNS = {"man", "men", "boy", "boys", "father", "fathers", "uncle", "uncles", "brother", "brothers", "son",
               "sons", "husband", "husbands", "king", "kings", "gentleman", "gentlemen", "actor", "actors", "waiter",
               "waiters", "nephew", "nephews", "grandfather", "grandfathers", "prince", "groom", "guy", "guys"}


@lru_cache(maxsize=None)
def _gendered_names():
    global _WARNED_NAMES
    try:
        from nltk.corpus import names
        f, m = set(names.words("female.txt")), set(names.words("male.txt"))
        return frozenset(f - m), frozenset(m - f)
    except Exception:
        if not _WARNED_NAMES:
            _WARNED_NAMES = True
            warnings.warn(
                "NLTK 'names' corpus is not available; referent_gender will not match first names. "
                "Install nltk and run: python -c \"import nltk; nltk.download('names')\"",
                RuntimeWarning,
                stacklevel=2,
            )
        return frozenset(), frozenset()


def referent_gender(ctx, gender="female", token="last"):
    names = _gendered_names()[0 if gender == "female" else 1]
    nouns = _FEMALE_NOUNS if gender == "female" else _MALE_NOUNS
    spans = [(s, e) for s, e in _words(ctx.tokens)
             if (w := "".join(ctx.tokens[s:e + 1]).strip()) in names or w.lower() in nouns]
    return _mark(ctx.T, spans, token)


@lru_cache(maxsize=None)
def _is_person_word(w: str) -> bool:
    wn = _ensure_wordnet()
    if wn is None or not w.isalpha():
        return False
    base = wn.morphy(w.lower(), wn.NOUN)
    return base is not None and any(s.lexname() == "noun.person" for s in wn.synsets(base, pos=wn.NOUN))


def _person_spans(tokens):
    out = []
    for s, e in _words(tokens):
        w = "".join(tokens[s:e + 1]).strip()
        if _is_person_word(w) or _is_name(tokens, s):
            out.append((s, e))
    return out


def person_noun(ctx, token="last"):
    return _mark(ctx.T, _person_spans(ctx.tokens), token)


def subject_noun(ctx, token="last"):
    toks, spans = ctx.tokens, set()
    for i in range(_first(toks), ctx.T):
        for k in (_clause_subject(toks, i, embedded=False), _latest_subject(toks, i)):
            if k is not None and k == _word_end(toks, k):
                spans.add((_word_start(toks, k), k))
    return _mark(ctx.T, sorted(spans), token)


def to_bos(ctx):
    return (ctx.j == 0).astype(float) + 0 * ctx.i


def _one_key(ctx, pick, token="last"):
    S = np.zeros((ctx.T, ctx.T))
    for i in range(1, ctx.T):
        k = pick(ctx.tokens, i)
        if k is not None:
            s = _word_start(ctx.tokens, k) if token != "last" else k
            S[i, [s] if token == "first" else list(range(s, k + 1))] = 1.0
    return S


def attend_main_subject(ctx, token="last"):
    return _one_key(ctx, lambda toks, i: _clause_subject(toks, i, embedded=False), token)


def attend_clause_subject(ctx, token="last"):
    return _one_key(ctx, lambda toks, i: _clause_subject(toks, i, embedded=True), token)


def attend_nouns(ctx, token="last"):
    spans = [(s, e) for s, e, _ in _noun_spans(ctx.tokens)]
    S = np.zeros((ctx.T, ctx.T))
    for i in range(1, ctx.T):
        lo = _sentence_start(ctx.tokens, i)
        for s, e in spans:
            if lo <= s and e <= i:
                S[i, [e] if token == "last" else [s] if token == "first" else list(range(s, e + 1))] = 1.0
    return S


def attend_recent_noun(ctx, token="last"):
    spans = [(s, e) for s, e, _ in _noun_spans(ctx.tokens)]
    return _one_key(ctx, lambda toks, i: next((e for s, e in reversed(spans) if s >= _first(toks) and e <= i), None), token)


def prev_token(ctx):
    return (ctx.offset == 1).astype(float)


def _latest_subject(tokens, i):
    s = _sentence_start(tokens, i)
    for r in range(i, s - 1, -1):
        if tokens[r].strip().lower() in _CLAUSE_MARKERS:
            emb = next((e for k in range(r + 1, i + 1)
                        if _is_nominal(tokens, k) and (e := _word_end(tokens, k)) <= i), None)
            if emb is not None:
                return emb
            break
    return _clause_subject(tokens, i, embedded=False)


def attend_latest_subject(ctx, token="last"):
    return _one_key(ctx, _latest_subject, token)


def attend_latest_person(ctx, token="last", within_sentence=True):
    spans = _person_spans(ctx.tokens)
    S = np.zeros((ctx.T, ctx.T))
    for i in range(1, ctx.T):
        lo = _sentence_start(ctx.tokens, i) if within_sentence else _first(ctx.tokens)
        cand = [(s, e) for s, e in spans if lo <= s and e <= i]
        if cand:
            s, e = cand[-1]
            S[i, [e] if token == "last" else [s] if token == "first" else list(range(s, e + 1))] = 1.0
    return S


def _bracket_annotations(ctx, k=64, nested=False):
    from pdec.ppt.formal import annotate
    syms = []
    for t in ctx.tokens:
        s = t.strip()
        syms.append(int(s) if s.isdigit() and int(s) < 2 * k else -1)
    syms = np.array(syms)
    ok = syms >= 0
    ann = annotate(syms.tolist(), k=k, nested=nested)
    ann["ok"] = ok
    return ann


def unmatched_open(ctx, k=64, nested=False, strength=8.0):
    a = _bracket_annotations(ctx, k, nested)
    return strength * (a["unmatched"] & a["ok"][None, :] & a["ok"][:, None]).astype(float)


def bracket_partner(ctx, k=64, nested=False, strength=8.0):
    a = _bracket_annotations(ctx, k, nested)
    S = np.zeros((ctx.T, ctx.T))
    for q in np.flatnonzero(~a["is_open"] & a["ok"] & (a["partner"] >= 0)):
        S[q, a["partner"][q]] = strength
    return S


def stack_top(ctx, k=64, strength=8.0):
    a = _bracket_annotations(ctx, k, nested=True)
    S = np.zeros((ctx.T, ctx.T))
    for q in np.flatnonzero(a["ok"] & (a["top"] >= 0)):
        S[q, a["top"][q]] = strength
    return S


def uniform_prefix(ctx):
    return np.zeros((ctx.T, ctx.T))


__all__ = [
    "plural_noun",
    "singular_noun",
    "controller_number",
    "determiner_number",
    "irregular_plural_noun",
    "referent_gender",
    "person_noun",
    "subject_noun",
    "to_bos",
    "attend_main_subject",
    "attend_clause_subject",
    "attend_nouns",
    "attend_recent_noun",
    "prev_token",
    "attend_latest_subject",
    "attend_latest_person",
    "unmatched_open",
    "bracket_partner",
    "stack_top",
    "uniform_prefix",
]
