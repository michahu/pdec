from __future__ import annotations

import numpy as np

LETTERS = [chr(ord("a") + i) for i in range(26)]
DIGITS = [str(i) for i in range(10)]


class Family:
    name = "base"
    skills: list[str]
    vocab: list[str]
    pad_id = 0
    max_len: int

    def __init__(self):
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def sample(self, k, n, rng):
        raise NotImplementedError

    def natural_weights(self):
        return np.ones(len(self.skills))

    def tokenizer(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast
        t = Tokenizer(WordLevel(vocab=self.id, unk_token="<bos>"))
        t.pre_tokenizer = WhitespaceSplit()
        return PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<bos>", pad_token="<bos>",
                                       unk_token="<bos>", clean_up_tokenization_spaces=False)

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)

    def _const(self, n, *toks):
        return np.tile(np.array([self.id[t] for t in toks], dtype=np.int64), (n, 1))


class Lego(Family):
    name = "lego"

    def __init__(self, k=5, chains=1, n_letters=26, natural=(1, 1, 1, 3, 5), lookup=False):
        assert k * chains <= n_letters
        self.k, self.chains, self.n_letters, self.lookup = k, chains, n_letters, lookup
        self.skills = (["lookup"] if lookup else []) + [f"depth{i}" for i in range(k)]
        self.vocab = ["<bos>", "Input:", "Output:", "=", "val", "not", ",", ".", "0", "1"] + LETTERS[:n_letters] \
            + (["def"] if lookup else [])
        self.max_len = 2 + 5 * k * chains + 5
        nat = list(natural) if len(natural) >= k else [1] * (k - len(natural)) + list(natural)
        self._natural = np.asarray(([1] if lookup else []) + nat[-k:], dtype=float)
        super().__init__()

    def natural_weights(self):
        return self._natural

    def sample(self, skill, n, rng, meta=False):
        k, c, I = self.k, self.chains, self.id
        lookup = self.lookup and skill == 0
        if self.lookup and not lookup:
            skill -= 1
        depth = rng.integers(0, k, n) if lookup else np.full(n, skill)
        vals = rng.integers(0, 2, (n, c, k))
        names = (np.argsort(rng.random((n, self.n_letters)), 1)[:, :c * k] + I["a"]).reshape(n, c, k)
        mod = np.where(vals[..., 1:] == vals[..., :-1], I["val"], I["not"])
        mod = np.concatenate([np.full((n, c, 1), I["val"]), mod], -1)
        arg = np.concatenate([I["0"] + vals[..., :1], names[..., :-1]], -1)
        clause = np.stack([names, np.full_like(names, I["="]), mod, arg, np.full_like(names, I[","])], -1)
        clause = clause.reshape(n, c * k, 5)
        order = np.argsort(rng.random((n, c * k)), 1)
        clause = np.take_along_axis(clause, order[:, :, None], 1)
        clause[:, -1, 4] = I["."]
        chain = rng.integers(0, c, n)
        r = np.arange(n)
        q_name, q_val = names[r, chain, depth], vals[r, chain, depth]
        if lookup:
            tail = [self._const(n, "def"), mod[r, chain, depth][:, None], arg[r, chain, depth][:, None]]
        else:
            tail = [self._const(n, "=", "val"), (I["0"] + q_val)[:, None]]
        ids = np.concatenate([self._const(n, "<bos>", "Input:"), clause.reshape(n, 5 * c * k),
                              self._const(n, "Output:"), q_name[:, None]] + tail, 1).astype(np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        mask[:, -2 if lookup else -1:] = True
        if meta:
            return ids, mask, dict(names=names, vals=vals, slot_clause=order, q_chain=chain, q_depth=depth)
        return ids, mask


class Addition(Family):
    name = "addition"

    def __init__(self, k=3, natural=(13, 14, 18)):
        self.k = k
        self.skills = [f"digit{i}" for i in range(k)]
        self.vocab = ["<bos>", "Input:", "Output:", "A", "=", "+", ",", "?"] + DIGITS
        self.max_len = 2 + 2 + 2 * k + 1 + 5 + 2
        self._natural = np.asarray(natural if len(natural) == k else np.ones(k), dtype=float)
        super().__init__()

    def natural_weights(self):
        return self._natural

    def sample(self, skill, n, rng):
        k, I = self.k, self.id
        hi = 10 ** k - 1
        a, b = rng.integers(0, hi, n), rng.integers(0, hi, n)
        p = 10 ** np.arange(k - 1, -1, -1)
        da, db = (a[:, None] // p) % 10, (b[:, None] // p) % 10
        ans = ((a + b) // 10 ** skill) % 10
        ids = np.concatenate([
            self._const(n, "<bos>", "Input:", "A", "="), I["0"] + da, self._const(n, "+"), I["0"] + db,
            self._const(n, ",", "A"), np.full((n, 1), I["0"] + skill), self._const(n, "=", "?", "Output:"),
            (I["0"] + ans)[:, None]], 1).astype(np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        mask[:, -1] = True
        return ids, mask


class Parity(Family):
    name = "parity"

    def __init__(self, n=24, sizes=(1, 2, 3, 4, 5, 6), support_seed=0, natural=(1, 1, 1, 3, 5)):
        self.n, self.sizes = n, list(sizes)
        k = len(self.sizes)
        perm = np.random.default_rng(support_seed).permutation(n)
        self.supports = [np.sort(perm[:m]) for m in self.sizes]
        self.skills = [f"deg{m}" for m in self.sizes]
        self.vocab = ["<bos>", "0", "1"] + [f"P{j}" for j in range(k)]
        self.max_len = n + 3
        nat = list(natural) if len(natural) >= k else [1] * (k - len(natural)) + list(natural)
        self._natural = np.asarray(nat[-k:], dtype=float)
        super().__init__()

    def natural_weights(self):
        return self._natural

    def sample(self, skill, n, rng):
        I = self.id
        bits = rng.integers(0, 2, (n, self.n))
        ans = bits[:, self.supports[skill]].sum(1) % 2
        ids = np.concatenate([self._const(n, "<bos>"), I["0"] + bits, self._const(n, f"P{skill}"),
                              (I["0"] + ans)[:, None]], 1).astype(np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        mask[:, -1] = True
        return ids, mask


FAMILIES = {"lego": Lego, "addition": Addition, "parity": Parity}


def make_family(name, **kw):
    return FAMILIES[name](**kw)


class SynthTask:
    seq_level = False
    objective = "kl"

    def __init__(self, tokenizer=None, family="lego", family_kwargs=None, skills=None, heldout=False, seed=0):
        self.family = make_family(family, **(family_kwargs or {}))
        self.skills = list(range(len(self.family.skills))) if skills is None else list(skills)
        self.rng = np.random.default_rng(seed + (7919 if heldout else 0))
        self.cands = list(range(1, len(self.family.vocab)))
        self.name = f"synth_{family}_" + "-".join(self.family.skills[s] for s in self.skills)

    def batch(self, bz, device):
        import torch
        counts = self.rng.multinomial(bz, np.ones(len(self.skills)) / len(self.skills))
        parts = [self.family.sample(s, int(c), self.rng) for s, c in zip(self.skills, counts) if c > 0]
        T = max(p[0].shape[1] for p in parts)
        pad = self.family.pad_id
        ids = np.concatenate([np.pad(p[0], ((0, 0), (0, T - p[0].shape[1])), constant_values=pad) for p in parts])
        mask = np.concatenate([np.pad(p[1], ((0, 0), (0, T - p[1].shape[1]))) for p in parts])
        valid = np.concatenate([np.pad(np.ones_like(p[1]), ((0, 0), (0, T - p[1].shape[1]))) for p in parts])
        ids = torch.as_tensor(ids, device=device)
        labels = torch.where(torch.as_tensor(mask, device=device), ids, -100)
        return ids, labels, torch.as_tensor(valid, device=device).bool(), None

    def describe(self):
        ids, _ = self.family.sample(self.skills[0], 1, np.random.default_rng(0))
        return f"{self.name}: e.g. {self.family.decode(ids[0])}"
