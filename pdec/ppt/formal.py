from __future__ import annotations

import random

import numpy as np

from ..tasks import MinimalPairTask

K = 64


def shuffle_dyck(rng, length, k=K, p_open=0.5, max_depth=16):
    seq, counts, depth = [], [0] * k, 0
    while len(seq) < length:
        if depth == 0 or (depth < max_depth and rng.random() < p_open):
            b = rng.randint(0, k - 1)
            seq.append(b)
            counts[b] += 1
            depth += 1
        else:
            b = rng.choice([i for i, c in enumerate(counts) if c > 0])
            seq.append(b + k)
            counts[b] -= 1
            depth -= 1
    return seq


def k_dyck(rng, length, k=K, max_depth=16, max_word=510):
    seq = []
    while len(seq) < length:
        word, stack = [], []
        b = rng.randint(0, k - 1)
        word.append(b)
        stack.append(b)
        while len(word) < max_word:
            if len(stack) < max_depth and rng.random() < 0.5:
                if len(word) >= max_word - 1:
                    word.append(stack.pop() + k)
                    continue
                b = rng.randint(0, k - 1)
                word.append(b)
                stack.append(b)
            else:
                word.append(stack.pop() + k)
                if not stack:
                    break
        while stack:
            word.append(stack.pop() + k)
        seq.extend(word)
    return seq[:length]


def partners(seq, k=K, nested=False):
    partner = np.full(len(seq), -1)
    stacks = [[] for _ in range(k)] if not nested else None
    stack = []
    for i, s in enumerate(seq):
        if s < 0 or s >= 2 * k:
            continue
        if s < k:
            (stack if nested else stacks[s]).append(i)
        else:
            st = stack if nested else stacks[s - k]
            if st and (not nested or seq[st[-1]] == s - k):
                j = st.pop()
                partner[i], partner[j] = j, i
    return partner


def annotate(seq, k=K, nested=False):
    seq = np.asarray(seq)
    T = len(seq)
    is_open = (seq >= 0) & (seq < k)
    is_close = (seq >= k) & (seq < 2 * k)
    typ = np.where(is_open | is_close, seq % k, -1)
    depth = np.cumsum(np.where(is_open, 1, np.where(is_close, -1, 0)))
    partner = partners(seq.tolist(), k, nested)
    close_at = np.where(is_open & (partner >= 0), partner, T)
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    unmatched = is_open[None, :] & (j <= i) & (i < close_at[None, :])
    top = np.full(T, -1)
    if nested:
        stack = []
        for t in range(T):
            if is_open[t]:
                stack.append(t)
            elif is_close[t] and stack and partner[t] == stack[-1]:
                stack.pop()
            top[t] = stack[-1] if stack else -1
    return dict(is_open=is_open, type=typ, depth=depth, partner=partner, unmatched=unmatched, top=top)


def rand_seq(rng, length, n_sym=K):
    return [rng.randint(0, n_sym - 1) for _ in range(length)]


def to_text(seq):
    return " ".join(map(str, seq))


def _tok_ids_no_special(tokenizer, text: str) -> list[int]:
    try:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])
    except TypeError:
        return list(tokenizer(text)["input_ids"])


def dyck_symbol_ids(tokenizer, k=K) -> tuple[list[int], str]:
    n_sym = 2 * k
    space = [_tok_ids_no_special(tokenizer, f" {s}") for s in range(n_sym)]
    if all(len(x) == 1 for x in space):
        ids = [x[0] for x in space]
        if len(set(ids)) == n_sym:
            return ids, "space_int"

    direct = [_tok_ids_no_special(tokenizer, str(s)) for s in range(n_sym)]
    if all(len(x) == 1 for x in direct):
        ids = [x[0] for x in direct]
        if len(set(ids)) == n_sym:
            return ids, "direct_int"

    special = {
        tid
        for tid in (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
        )
        if tid is not None
    }
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        vocab_size = len(tokenizer.get_vocab())
    ids = [i for i in range(vocab_size) if i not in special][:n_sym]
    if len(ids) < n_sym:
        raise ValueError(f"Tokenizer vocab_size={vocab_size} too small for {n_sym} Dyck symbols")
    return ids, "offset_id"


def encode_dyck_seq(tokenizer, seq, k=K) -> list[int]:
    sym_ids, mode = dyck_symbol_ids(tokenizer, k=k)
    if mode == "space_int":
        ids = _tok_ids_no_special(tokenizer, to_text(seq))
        if len(ids) == len(seq):
            return ids
    return [sym_ids[int(s)] for s in seq]


def make_pairs(kind, n, t_min=16, t_max=64, seed=0, k=K, max_depth=16, p_open=0.5):
    rng = random.Random(seed)
    nested = kind.startswith("nested")
    out = []
    while len(out) < n:
        T = rng.randint(t_min, t_max)
        seq = k_dyck(rng, T, k, max_depth) if nested else shuffle_dyck(rng, T, k, p_open, max_depth)
        counts = np.bincount([s for s in seq if s < k], minlength=k) - np.bincount([s - k for s in seq if s >= k],
                                                                                   minlength=k)
        open_types = [t for t in range(k) if counts[t] > 0]
        if not open_types:
            continue
        closed = [t for t in range(k) if counts[t] == 0]
        if kind == "shuffle":
            good, bad = rng.choice(open_types), rng.choice(closed)
        elif kind == "shuffle_seen":
            seen = sorted({s % k for s in seq} - set(open_types))
            if not seen:
                continue
            good, bad = rng.choice(open_types), rng.choice(seen)
        else:
            stack = []
            for s in seq:
                if s < k:
                    stack.append(s)
                else:
                    stack.pop()
            if not stack:
                continue
            good = stack[-1]
            if kind == "nested":
                bad = rng.choice([t for t in range(k) if t not in stack])
            else:
                below = sorted(set(stack[:-1]) - {good})
                if not below:
                    continue
                bad = rng.choice(below)
        out.append((to_text(seq), f" {good + k}", f" {bad + k}"))
    return out


class DyckTask(MinimalPairTask):
    VARIANTS = ("shuffle", "shuffle_seen", "nested", "nested_top")

    def __init__(self, tokenizer, variant="shuffle", n=4000, t_min=16, t_max=64, heldout=False, seed=0, bos=False,
                 **gen):
        assert variant in self.VARIANTS, variant
        self.name = f"dyck_{variant}"
        self.variant = variant
        k = gen.get("k", K)
        examples = make_pairs(variant, n // 4 if heldout else n, t_min, t_max, seed=(10_007 if heldout else 0) + seed,
                              **gen)
        sym_ids, mode = dyck_symbol_ids(tokenizer, k=k)
        if mode == "space_int":
            super().__init__(tokenizer, examples, seed, bos)
            return
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is None:
            bos_id = getattr(tokenizer, "eos_token_id", None)
        if bos_id is None:
            bos_id = 0
        self.bos = bos_id
        self.tok, self.use_bos, self.n_context = tokenizer, bos, (0, 0)
        self.items, self.sentences, self.n_dropped = [], [], 0
        for prefix, good, bad in examples:
            seq = [int(x) for x in prefix.split()]
            p = [sym_ids[s] for s in seq]
            g = sym_ids[int(good.strip())]
            b = sym_ids[int(bad.strip())]
            self.sentences.append(prefix + good + ".")
            self.items.append((([self.bos] if bos else []) + p, g, b, prefix))
        self.cands = sorted({t for ids, g, b, _ in self.items for t in ids[1:] + [g, b]})
        self.rng = random.Random(seed)
        self._order = []
