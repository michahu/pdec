from __future__ import annotations

import numpy as np


class Policy:
    def __init__(self, K):
        self.K = K

    def weights(self):
        raise NotImplementedError

    def update(self, step, losses, counts):
        pass

    def observe_eval(self, step, losses):
        pass

    def state(self):
        return {"w": [round(float(x), 4) for x in self.weights()]}


class StaticPolicy(Policy):
    def __init__(self, K, w):
        super().__init__(K)
        w = np.asarray(w, dtype=float)
        assert w.shape == (K,) and (w >= 0).all() and w.sum() > 0
        self.w = w / w.sum()

    def weights(self):
        return self.w


class CurriculumPolicy(Policy):
    def __init__(self, K, threshold=0.05, floor=0.1, ema=0.9):
        super().__init__(K)
        self.threshold, self.floor, self.ema = threshold, floor, ema
        self.loss = np.full(K, np.nan)
        self.current = 0

    def weights(self):
        w = np.full(self.K, self.floor / self.K)
        w[self.current] += 1 - self.floor
        return w

    def update(self, step, losses, counts):
        seen = ~np.isnan(losses)
        old = np.where(np.isnan(self.loss), losses, self.loss)
        self.loss = np.where(seen, self.ema * old + (1 - self.ema) * losses, self.loss)
        while self.current < self.K - 1 and self.loss[self.current] < self.threshold:
            self.current += 1

    def state(self):
        return {"w": [round(float(x), 4) for x in self.weights()], "current": self.current}


SKILLIT_GRAPHS = {
    "lego": [[1, 0, 0, 0, 0], [1, 1, 1, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]],
    "addition": [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
}
SKILLIT_DEFAULTS = {"lego": dict(eta=0.5, update_every=1000), "addition": dict(eta=0.1, update_every=1200)}


class SkillItPolicy(Policy):

    def __init__(self, K, graph, eta=0.5, window=3, update_every=1000):
        super().__init__(K)
        A = np.asarray(graph, dtype=float)
        assert A.shape == (K, K), (A.shape, K)
        self.A = np.where((A == 1) & ~np.eye(K, dtype=bool), 0.5, A)
        self.eta, self.window, self.update_every = eta, window, update_every
        self.evals = []
        self.w = self._mw(np.ones(K))

    def _mw(self, loss):
        z = self.eta * self.A @ loss
        w = np.exp(z - z.max())
        return w / w.sum()

    def weights(self):
        return self.w

    def observe_eval(self, step, losses):
        self.evals.append(np.asarray(losses, dtype=float))
        if step > 0 and step % self.update_every == 0:
            self.w = self._mw(np.sum(self.evals[-self.window:], 0))

    def state(self):
        s = super().state()
        if self.evals:
            s["loss"] = self.evals[-1].round(4).tolist()
        return s


def make_policy(name, family, **kw):
    K = len(family.skills)
    if name == "uniform":
        return StaticPolicy(K, np.ones(K))
    if name == "natural":
        return StaticPolicy(K, family.natural_weights())
    if name == "static":
        return StaticPolicy(K, kw["w"])
    if name == "curriculum":
        return CurriculumPolicy(K, **kw)
    if name == "ado":
        from .ado import AdoPolicy
        return AdoPolicy(K, prior=family.natural_weights(), **kw)
    if name == "skillit":
        graph = kw.pop("graph", None)
        if graph is None:
            assert family.name in SKILLIT_GRAPHS and family.skills[0] in ("depth0", "digit0"), \
                f"no published Skill-it graph for {family.name} {family.skills}; pass policy_kwargs.graph"
            full = np.asarray(SKILLIT_GRAPHS[family.name])
            assert K <= len(full), f"Skill-it's {family.name} graph has {len(full)} skills; pass policy_kwargs.graph"
            graph = full[:K, :K]
        return SkillItPolicy(K, graph, **{**SKILLIT_DEFAULTS.get(family.name, {}), **kw})
    if name == "episelect":
        from .episelect import EpiSelectPolicy
        return EpiSelectPolicy(K, prior=family.natural_weights(), **kw)
    raise ValueError(name)
