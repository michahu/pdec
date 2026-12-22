from __future__ import annotations

import numpy as np

from . import train as T
from .policies import Policy, make_policy as _make_policy
from .skills import make_family as _make_family


class SkillItTargetPolicy(Policy):
    def __init__(self, K, graph, train_skills, targets, eta=0.1, window=3, update_every=1200):
        super().__init__(K)
        self.train = list(train_skills)
        self.targets = list(targets)
        A = np.asarray(graph, dtype=float)
        n = len(self.train)
        assert A.shape == (n, n)
        A = np.where((A == 1) & ~np.eye(n, dtype=bool), 0.5, A)
        self.A = A[:, [self.train.index(t) for t in self.targets]]
        self.eta, self.window, self.update_every = eta, window, update_every
        self.evals = []
        self.w = self._mw(np.ones(len(self.targets)))

    def _mw(self, loss):
        z = self.eta * self.A @ loss
        w = np.zeros(self.K)
        w[self.train] = np.exp(z - z.max())
        return w / w.sum()

    def weights(self):
        return self.w

    def observe_eval(self, step, losses):
        self.evals.append(np.asarray(losses, dtype=float)[self.targets])
        if step > 0 and step % self.update_every == 0:
            self.w = self._mw(np.mean(self.evals[-self.window:], 0))


def make_policy(name, family, **kw):
    if name == "skillit_target":
        return SkillItTargetPolicy(len(family.skills), **kw)
    return _make_policy(name, family, **kw)


class BPEFamily:

    def __init__(self, base, tok):
        self.base, self.tok = base, tok
        self.name, self.skills = base.name, base.skills
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.map = []
        for i, w in enumerate(base.vocab):
            ids = [] if w == "<bos>" else tok.encode(" " + w, add_special_tokens=False)
            self.map.append(ids)
        first = base.vocab.index("Input:") if "Input:" in base.vocab else None
        self.first_map = {first: tok.encode("Input:", add_special_tokens=False)} if first is not None else {}
        self.vocab = list(range(len(tok)))
        self.max_len = 4 * base.max_len

    def natural_weights(self):
        return self.base.natural_weights()

    def tokenizer(self):
        return self.tok

    def sample(self, k, n, rng):
        ids, mask = self.base.sample(k, n, rng)
        rows, mrows = [], []
        for t in range(ids.shape[1]):
            col = ids[:, t]
            exp = [self.first_map.get(int(c), self.map[int(c)]) if t == 1 else self.map[int(c)] for c in col]
            L = {len(e) for e in exp}
            assert len(L) == 1, (t, L)
            L = L.pop()
            if L == 0:
                continue
            rows.append(np.array(exp, dtype=np.int64))
            m = np.zeros((n, L), dtype=bool)
            m[:, -1] = mask[:, t]
            mrows.append(m)
        return np.concatenate(rows, 1), np.concatenate(mrows, 1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append")
    args = ap.parse_args()
    cfg = T.load_cfg(args.config, args.set)
    init = cfg.get("init")
    T.make_policy = make_policy
    if init:
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
        rev = cfg.get("init_revision")
        tok = AutoTokenizer.from_pretrained(init, revision=cfg.get("tokenizer_revision", "main"))
        T.make_family = lambda name, **kw: BPEFamily(_make_family(name, **kw), tok)
        T.build_model = lambda c, vocab_size, max_len: GPTNeoXForCausalLM.from_pretrained(init, revision=rev)
    lr_at = T.lr_at

    def lr_linear(step, c):
        if c["schedule"] != "linear":
            return lr_at(step, c)
        if step < c["warmup"]:
            return c["lr"] * step / max(1, c["warmup"])
        return c["lr"] * max(0.0, (c["steps"] - step) / max(1, c["steps"] - c["warmup"]))
    T.lr_at = lr_linear
    T.run(cfg, args.out)


if __name__ == "__main__":
    main()
