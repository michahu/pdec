from functools import lru_cache

try:
    from nltk.corpus import wordnet as _wn
    _wn.synsets("dog")
except Exception:
    _wn = None

CLAUSE_MARKERS = {"that", "who", "which", "whom"}
SENTENCE_END = {".", "!", "?"}
PLURAL_LEMMAS = {"people", "police", "cattle", "clergy", "personnel", "men", "women", "children", "feet", "teeth"}
DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "his", "her", "their", "my", "our", "your",
               "some", "every", "each", "no"}
SINGULAR_VERBS = {"is", "was", "has", "does"}

SIGNALS = ("main", "latest", "here", "main_after_context", "bias_after_context")
WEIGHTS = {
    "noun_here": {
        "main": 0.408,
        "latest": 1.795,
        "here": 1.476,
        "main_after_context": 0.298,
        "bias_after_context": 0.068,
        "bias": 0.962
    },
    "verb_here": {
        "main": 0.505,
        "latest": -0.396,
        "here": 0.0,
        "main_after_context": 0.517,
        "bias_after_context": -0.244,
        "bias": 1.143
    },
    "pair_bias": {
        "does/do": 0.0,
        "goes/go": -0.223,
        "has/have": -0.498,
        "is/are": -0.673
    },
}


@lru_cache(maxsize=None)
def noun_number(word: str) -> int:
    w = word.lower()
    if _wn is None or not w.isalpha() or not word.islower() or len(w) < 2:
        return 0
    if w in PLURAL_LEMMAS:
        return 1
    base = _wn.morphy(w, _wn.NOUN)
    if base is None or not _wn.synsets(base, pos=_wn.NOUN):
        return 0
    if base == w and w.endswith("s") and _wn.synsets(w[:-1], pos=_wn.NOUN):
        return 1
    return 1 if base != w else -1


def nouns_in(words):
    return [k for k in range(1, len(words)) if words[k - 1].lower() in DETERMINERS and noun_number(words[k])]


def words_of_last_sentence(tokens):
    start = 1 if tokens and tokens[0] == "<|endoftext|>" else 0
    for k in range(len(tokens) - 1, start, -1):
        if tokens[k - 1].strip() in SENTENCE_END:
            start = k
            break
    words = []
    for t in tokens[start:]:
        if words and t[:1].isalpha():
            words[-1] += t
        else:
            words.append(t.strip())
    return words


def main_subject(words):
    nouns = nouns_in(words)
    return words[nouns[0]] if nouns else None


def latest_subject(words):
    for r in range(len(words) - 1, -1, -1):
        if words[r].lower() in CLAUSE_MARKERS:
            emb = [k for k in nouns_in(words) if k > r]
            if emb:
                return words[emb[0]]
            break
    return main_subject(words)


def word_here(words):
    return words[-1] if words and len(words) - 1 in nouns_in(words) else None


def verb_is_plural(verb: str) -> bool:
    v = verb.strip()
    return not (v in SINGULAR_VERBS or v.endswith("s"))


def after_context(tokens):
    return any(t.strip() in SENTENCE_END for t in tokens)


def signals(tokens):
    words = words_of_last_sentence(tokens)
    sig = {"main": noun_number(main_subject(words) or ""),
           "latest": noun_number(latest_subject(words) or ""),
           "here": noun_number(word_here(words) or "")}
    ctx = after_context(tokens)
    sig["main_after_context"] = sig["main"] * ctx
    sig["bias_after_context"] = float(ctx)
    regime = "noun_here" if sig["here"] else "verb_here"
    return sig, regime


def plural_preference(tokens, pair):
    sig, regime = signals(tokens)
    if not sig["main"]:
        return None
    w = WEIGHTS[regime]
    return w["bias"] + sum(w[k] * sig[k] for k in SIGNALS) + WEIGHTS["pair_bias"].get(pair, 0.0)


def choose(tokens, candidates):
    a, b = candidates
    plural, singular = (a, b) if verb_is_plural(a) else (b, a)
    if verb_is_plural(singular) or not verb_is_plural(plural):
        return None, 0.0
    score = plural_preference(tokens, f"{singular.strip()}/{plural.strip()}")
    if score is None:
        return None, 0.0
    return (plural if score > 0 else singular), abs(score)
