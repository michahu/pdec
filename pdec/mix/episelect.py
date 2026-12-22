from __future__ import annotations

import numpy as np
import torch
from scipy.signal import savgol_filter

from .ado import AdoPolicy, clip_min_probability


def init_scalars():
    A, B, E = np.meshgrid(np.arange(0, 0.9, 0.1), np.arange(-2, 7, 1.0), np.arange(-2, 2.5, 0.5), indexing="ij")
    return np.stack([A, B, E], -1).reshape(-1, 3)


def fit_cross_scaling_laws(n_KxT, loss_KxT, alpha_max=0.8, a_max=6.5, e_min=0.5, huber_delta=1e-3, steps=None,
                           lr=0.05, device=None, max_points=200, seed=21, tilt=10.0):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    K, T = loss_KxT.shape
    if T > max_points:
        keep = np.unique(np.linspace(0, T - 1, max_points).round().astype(int))
        n_KxT, loss_KxT = n_KxT[:, keep], loss_KxT[:, keep]
    steps = steps or (1500 if dev.type == "cuda" else 600)
    scalars, rng = init_scalars(), np.random.default_rng(seed)
    G = len(scalars)
    gam = np.stack([rng.dirichlet(np.where(np.arange(K) == m, tilt, 1.0)) for m in range(K)])
    p0 = np.concatenate([np.broadcast_to(np.log(gam)[:, None], (K, G, K)),
                         np.broadcast_to(scalars[None], (K, G, 3))], -1)
    threads = torch.get_num_threads()
    if dev.type == "cpu":
        torch.set_num_threads(min(threads, 2))
    try:
        p = torch.tensor(p0, dtype=torch.float64, device=dev, requires_grad=True)
        logn = torch.as_tensor(np.log(np.maximum(n_KxT, 1.0)).T, dtype=torch.float64, device=dev)
        target = torch.as_tensor(np.log(np.maximum(loss_KxT, 1e-12)), dtype=torch.float64, device=dev)[:, None]

        def objective(p):
            lg = torch.log_softmax(p[..., :K], -1)
            al, b, e = p[..., K:K + 1], p[..., K + 1:K + 2], p[..., K + 2:K + 3]
            logx = torch.logsumexp(lg[:, :, None, :] + logn[None, None], -1)
            pred = torch.logaddexp(b - al * logx, e.expand_as(logx))
            d = (target - pred).abs()
            hub = torch.where(d > huber_delta, huber_delta * (d - 0.5 * huber_delta), 0.5 * d ** 2).sum(-1)
            pen = ((al - alpha_max).clamp(min=0) - al.clamp(max=0.001) + (b - a_max).clamp(min=0)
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
            best = p[torch.arange(K, device=dev), val.argmin(1)]
            best[:, :K] = torch.log_softmax(best[:, :K], -1)
            return best.cpu().numpy()
    finally:
        torch.set_num_threads(threads)


def cross_scaling_law(params, n_K):
    K = len(n_K)
    gamma, al, b, e = np.exp(params[:, :K]), params[:, K], params[:, K + 1], params[:, K + 2]
    x = gamma @ np.maximum(n_K, 1.0)
    return np.exp(e) + np.exp(b) * x ** -al


def epiplexity_grads(params, n_K):
    K = len(n_K)
    n = np.maximum(n_K, 1.0)
    gamma, al, e = np.exp(params[:, :K]), params[:, K], params[:, K + 2]
    dS = al * (cross_scaling_law(params, n) - np.exp(e))
    return ((gamma * n[:, None]) / (gamma @ n)[:, None] * dS[:, None]).sum(0)


class EpiSelectPolicy(AdoPolicy):
    def __init__(self, K, prior=None, uniform_prior=False, tau=1.0, ema=0.9, start_step=1000, ignore_steps=1000,
                 update_interval=1000, fit_stride=20, savgol_window=101, min_prob=1e-8, use_prior=False,
                 use_credit_assignment=False, do_global_avg=True, alpha_max=2.0, a_max=20.0, e_min=-12.0):
        super().__init__(K, prior=prior, uniform_prior=uniform_prior, start_step=start_step,
                         ignore_steps=ignore_steps, update_interval=update_interval, use_same_step_size=False,
                         min_prob=min_prob, alpha_max=alpha_max, a_max=a_max, e_min=e_min,
                         savgol_window=savgol_window, fit_stride=fit_stride)
        self.tau, self.ema = tau, ema
        self.use_prior, self.use_credit_assignment, self.do_global_avg = use_prior, use_credit_assignment, do_global_avg
        self.grad = None

    def _fit(self):
        loss = np.array(self.loss).T
        T = loss.shape[1]
        if T <= self.ignore_steps + self.fit_stride * 3:
            return None
        n = np.cumsum(np.array(self.cnt), 0).T
        win = min(self.savgol_window, T - (1 - T % 2))
        smooth = savgol_filter(loss, win, 3, axis=-1) if win > 3 else loss
        idx = np.arange(self.ignore_steps, T, self.fit_stride)
        return fit_cross_scaling_laws(n[:, idx], smooth[:, idx], **self.bounds)

    def _policy(self, step):
        n = np.array(self.cnt).sum(0).astype(float)
        self.grad = epiplexity_grads(self.params, n)
        w = np.exp((self.grad - self.grad.max()) / self.tau)
        if self.use_prior:
            w = w * self.prior
        if self.use_credit_assignment:
            w = w * self.h ** self.history_power
        d = w / w.sum() if w.sum() > 0 and np.isfinite(w).all() else np.ones(self.K) / self.K
        self.p = clip_min_probability(self.ema * self.p_avg + (1 - self.ema) * d, self.min_prob)
        self.p_avg = (1 - 1 / (step + 1)) * self.p_avg + self.p / (step + 1) if self.do_global_avg else self.p

    def state(self):
        s = {"w": [round(float(x), 4) for x in self.weights()]}
        if self.params is not None:
            K = self.K
            s["fit"] = {"gamma": np.exp(self.params[:, :K]).round(3).tolist(),
                        "alpha": self.params[:, K].round(4).tolist(),
                        "beta": np.exp(self.params[:, K + 1]).round(3).tolist(),
                        "irreducible": np.exp(self.params[:, K + 2]).tolist()}
            s["grad"] = None if self.grad is None else self.grad.round(5).tolist()
        return s
