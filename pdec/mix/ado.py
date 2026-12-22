from __future__ import annotations

import numpy as np
import torch
from scipy.signal import savgol_filter

from .policies import Policy


def clip_min_probability(probs, min_prob):
    total_deficit = max(min_prob * len(probs) - probs.sum(), 0)
    scaled = probs * (1 - total_deficit) / probs.sum()
    clipped = np.maximum(scaled, min_prob)
    return clipped / clipped.sum()


def fit_scaling_laws(n_T, loss_KxT, alpha_max=0.8, a_max=6.5, e_min=0.5, huber_delta=1e-3, steps=None, lr=0.05,
                     device=None, max_points=200):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if len(n_T) > max_points:
        keep = np.unique(np.linspace(0, len(n_T) - 1, max_points).round().astype(int))
        n_T, loss_KxT = n_T[keep], loss_KxT[:, keep]
    steps = steps or (1500 if dev.type == "cuda" else 600)
    threads = torch.get_num_threads()
    if dev.type == "cpu":
        torch.set_num_threads(min(threads, 2))
    try:
        return _fit(n_T, loss_KxT, alpha_max, a_max, e_min, huber_delta, steps, lr, dev)
    finally:
        torch.set_num_threads(threads)


def _fit(n_T, loss_KxT, alpha_max, a_max, e_min, huber_delta, steps, lr, dev):
    K = loss_KxT.shape[0]
    grid = torch.stack(torch.meshgrid(torch.arange(-2, 6, 1.0), torch.arange(-2, 2, 0.5), torch.arange(0, 0.8, 0.1),
                                      indexing="ij"), -1).reshape(-1, 3).double().to(dev)
    p = grid[None].repeat(K, 1, 1).clone().requires_grad_(True)
    logn = torch.as_tensor(np.log(np.maximum(n_T, 1.0)), dtype=torch.float64, device=dev)
    target = torch.as_tensor(np.log(np.maximum(loss_KxT, 1e-12)), dtype=torch.float64, device=dev)[:, None]

    def objective(p):
        a, e, al = p[..., 0:1], p[..., 1:2], p[..., 2:3]
        pred = torch.logaddexp(a - al * logn, e.expand(-1, -1, logn.numel()))
        d = (target - pred).abs()
        hub = torch.where(d > huber_delta, huber_delta * (d - 0.5 * huber_delta), 0.5 * d ** 2).sum(-1)
        pen = ((al - alpha_max).clamp(min=0) - al.clamp(max=0.001) + (a - a_max).clamp(min=0)
               - (e - e_min).clamp(max=0)).squeeze(-1)
        return hub + pen

    opt = torch.optim.Adam([p], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        objective(p).sum().backward()
        opt.step()
    with torch.no_grad():
        val = objective(p)
        val = torch.where(torch.isfinite(val), val, torch.full_like(val, float("inf")))
        best = val.argmin(1)
        return p[torch.arange(K, device=dev), best].cpu().numpy()


def scaling_law(params_Kx3, n):
    a, e, al = params_Kx3[:, 0], params_Kx3[:, 1], params_Kx3[:, 2]
    return np.exp(e) + np.exp(a) / n ** al


class AdoPolicy(Policy):
    def __init__(self, K, prior=None, start_step=500, ignore_steps=500, update_interval=1000, use_same_step_size=True,
                 gamma=0.9, history_power=0.5, min_prob=0.01, mix_new=0.1, alpha_floor=0.05,
                 alpha_max=2.0, a_max=20.0, e_min=-12.0, savgol_window=101, fit_stride=10, uniform_prior=False):
        super().__init__(K)
        prior = np.ones(K) if prior is None or uniform_prior else np.asarray(prior, dtype=float)
        self.prior = prior / prior.sum()
        self.start_step, self.ignore_steps, self.update_interval = start_step, ignore_steps, update_interval
        self.use_same_step_size, self.gamma, self.history_power = use_same_step_size, gamma, history_power
        self.min_prob, self.mix_new, self.alpha_floor = min_prob, mix_new, alpha_floor
        self.bounds = dict(alpha_max=alpha_max, a_max=a_max, e_min=e_min)
        self.savgol_window, self.fit_stride = savgol_window, fit_stride
        self.cnt = []
        self.loss = []
        self.h = self.prior.copy()
        self.p = self.prior.copy()
        self.p_avg = self.prior.copy()
        self.params = None
        self.rate = None

    def weights(self):
        return self.p

    def update(self, step, losses, counts):
        counts = np.asarray(counts)
        inc = np.full(self.K, counts.sum()) if self.use_same_step_size else counts
        self.cnt.append(inc)
        dist = counts / counts.sum()
        self.h = self.gamma * self.h + (1 - self.gamma) * dist
        prev = self.loss[-1] if self.loss else np.full(self.K, np.nanmean(losses))
        self.loss.append(np.where(np.isnan(losses), prev, losses))

        if step >= self.start_step and step % self.update_interval == 0:
            params = self._fit()
            if params is not None and np.isfinite(params).all():
                self.params = params
        if step >= self.start_step and self.params is not None:
            self._policy(step)

    def _fit(self):
        loss = np.array(self.loss).T
        T = loss.shape[1]
        if T <= self.ignore_steps + self.fit_stride * 3:
            return None
        n = np.cumsum(np.array(self.cnt), 0).T
        win = min(self.savgol_window, T - (1 - T % 2))
        smooth = savgol_filter(loss, win, 3, axis=-1) if win > 3 else loss
        idx = np.arange(self.ignore_steps, T, self.fit_stride)
        if self.use_same_step_size:
            return fit_scaling_laws(n[0, idx], smooth[:, idx], **self.bounds)
        return np.stack([fit_scaling_laws(n[k, idx], smooth[k:k + 1, idx], **self.bounds)[0] for k in range(self.K)])

    def _policy(self, step):
        n = np.maximum(np.array(self.cnt).sum(0).astype(float), 1.0)
        a, e, al = self.params[:, 0], self.params[:, 1], np.maximum(self.params[:, 2], self.alpha_floor)
        cur = np.exp(e) + np.exp(a) / n ** self.params[:, 2]
        self.rate = al * (cur - np.exp(e)) / n
        d = self.rate * self.prior * self.h ** self.history_power
        d = d / d.sum() if d.sum() > 0 and np.isfinite(d).all() else np.ones(self.K) / self.K
        d = clip_min_probability(d, self.min_prob)
        self.p = (1 - self.mix_new) * self.p_avg + self.mix_new * d
        self.p_avg = (1 - 1 / (step + 1)) * self.p_avg + d / (step + 1)

    def state(self):
        s = super().state()
        if self.params is not None:
            s["fit"] = {"a": self.params[:, 0].round(3).tolist(), "irreducible": np.exp(self.params[:, 1]).tolist(),
                        "alpha": self.params[:, 2].round(4).tolist()}
            s["rate"] = None if self.rate is None else self.rate.tolist()
            s["h"] = self.h.round(4).tolist()
        return s
