import json

import numpy as np
import pytest

from pdec.mix.ado import AdoPolicy, fit_scaling_laws
from pdec.mix.complexity import description_length_bits, strip_source
from pdec.mix.policies import make_policy
from pdec.mix.skills import SynthTask, make_family


def solve_lego(text):
    body, query = text.split("Output:")
    clauses = body.replace("<bos>", "").replace("Input:", "").replace(".", ",").split(",")
    defs = {}
    for c in clauses:
        if c.strip():
            lhs, _, mod, arg = c.split()
            defs[lhs] = (mod, arg)

    def value(v):
        mod, arg = defs[v]
        x = int(arg) if arg in "01" else value(arg)
        return x if mod == "val" else 1 - x
    return value(query.split()[0]), defs


@pytest.mark.parametrize("k,chains", [(5, 1), (4, 2), (3, 3)])
def test_lego_answers_and_depths(k, chains):
    fam = make_family("lego", k=k, chains=chains)
    rng = np.random.default_rng(0)
    for d in range(k):
        ids, mask, meta = fam.sample(d, 64, rng, meta=True)
        assert ids.shape[1] == fam.max_len and mask[:, -1].all() and mask.sum() == 64
        for row in ids:
            words = fam.decode(row).split()
            ans, defs = solve_lego(" ".join(words[:-1]))
            assert ans == int(words[-1])
            depth, v = 0, words[-4]
            while defs[v][1] not in "01":
                v, depth = defs[v][1], depth + 1
            assert depth == d
            assert len(defs) == k * chains


def test_addition_answers():
    fam = make_family("addition", k=3)
    rng = np.random.default_rng(0)
    for d in range(3):
        ids, _ = fam.sample(d, 64, rng)
        for row in ids:
            w = fam.decode(row).split()
            a, b = int("".join(w[4:7])), int("".join(w[8:11]))
            assert int(w[13]) == d and int(w[-1]) == ((a + b) // 10 ** d) % 10


def test_tokenizer_roundtrip_and_task():
    fam = make_family("lego", k=4, chains=2)
    tok = fam.tokenizer()
    ids, _ = fam.sample(2, 4, np.random.default_rng(1))
    assert tok(fam.decode(ids[0]))["input_ids"] == ids[0].tolist()
    assert [tok.decode([i]) for i in ids[0]] == fam.decode(ids[0]).split()
    t = SynthTask(family="lego", family_kwargs={"k": 4, "chains": 2}, skills=[1])
    x, labels, valid, alts = t.batch(8, "cpu")
    assert alts is None and valid.all() and ((labels != -100).sum(1) == 1).all()


def test_scaling_law_fit_recovers_params():
    n = np.arange(1, 3001) * 128.0
    true = np.array([[8.0, -6.0, 0.9], [3.0, -0.5, 0.3]])
    L = np.stack([np.exp(e) + np.exp(a) / n ** al for a, e, al in true])
    p = fit_scaling_laws(n[::10], L[:, ::10], alpha_max=2.0, a_max=20, e_min=-12, steps=800)
    assert np.allclose(p[:, 2], true[:, 2], atol=0.05)
    assert np.allclose(p[:, 0], true[:, 0], atol=0.3)


def test_policies_are_distributions():
    fam = make_family("lego", k=4, chains=2)
    rng = np.random.default_rng(0)
    for name, kw in [("uniform", {}), ("natural", {}), ("curriculum", {}),
                     ("episelect", dict(start_step=20, ignore_steps=10, update_interval=20, fit_stride=2)),
                     ("ado", dict(start_step=20, ignore_steps=10, update_interval=20))]:
        pol = make_policy(name, fam, **kw)
        for step in range(80):
            w = pol.weights()
            assert np.isclose(w.sum(), 1) and (w >= 0).all()
            counts = rng.multinomial(64, w)
            losses = np.where(counts > 0, 0.7 * np.exp(-step / (20 + 20 * np.arange(4))), np.nan)
            pol.update(step, losses, counts)
        json.dumps(pol.state())
    assert isinstance(pol, AdoPolicy) and pol.params is not None
    assert pol.weights().argmax() != 0 or pol.p_avg.argmax() != 0


def test_episelect_grads_and_fit():
    from pdec.mix.episelect import cross_scaling_law, epiplexity_grads, fit_cross_scaling_laws
    K = 3
    gamma = np.array([[0.8, 0.2, 0.0], [0.0, 1.0, 0.0], [0.1, 0.3, 0.6]])
    true = np.concatenate([np.log(gamma + 1e-12), np.array([[0.6, 2.0, -5.0], [0.3, 1.0, -4.0], [0.9, 3.0, -6.0]])], 1)
    n = np.array([3e4, 1e4, 5e4])
    fd = np.array([sum(-n[m] * (cross_scaling_law(true, n + h * np.eye(K)[k])[m]
                                - cross_scaling_law(true, n - h * np.eye(K)[k])[m]) / (2 * h) for m in range(K))
                   for k in range(K) for h in [1.0]])
    assert np.allclose(epiplexity_grads(true, n), fd, rtol=1e-4)
    t = np.arange(1, 2001)
    nKT = np.stack([128 * t * f for f in (0.5, 0.2, 0.3)])
    L = np.stack([cross_scaling_law(true, nKT[:, i]) for i in range(len(t))], 1)
    p = fit_cross_scaling_laws(nKT[:, ::10], L[:, ::10], alpha_max=2.0, a_max=20, e_min=-12, steps=800)
    assert np.allclose(p[:, K], true[:, K], atol=0.08)


def test_skillit_follows_graph_and_losses():
    pol = make_policy("skillit", make_family("lego", k=5))
    w0 = pol.weights()
    assert w0.argmax() == 1
    assert np.allclose(pol.A[1], [0.5, 1, 0.5, 0.5, 0])
    for step in range(0, 1001, 100):
        pol.observe_eval(step, np.array([0.7, 0.0, 0.7, 0.7, 0.7]))
    w = pol.weights()
    assert np.isclose(w.sum(), 1) and w[1] < w0[1] and np.allclose(w[[0, 2, 3, 4]], w[0])
    assert np.allclose(make_policy("skillit", make_family("lego", k=3, chains=2)).A, [[1, 0, 0], [.5, 1, .5], [0, 0, 1]])
    assert make_policy("skillit", make_family("addition", k=3)).eta == 0.1
    with pytest.raises(AssertionError):
        make_policy("skillit", make_family("lego", k=4, lookup=True))


def test_description_length_ignores_comments():
    a = 'def f(x):\n    """doc"""\n    # comment\n    return x + 1  # inline\n'
    b = "def f(x):\n    return x + 1\n"
    assert strip_source(a) == strip_source(b)
    assert description_length_bits(a)["bits_lzma"] == description_length_bits(b)["bits_lzma"]


def test_tiny_training_run(tmp_path):
    from pdec.mix.train import load_cfg, run
    cfg = load_cfg(None, ["device=cpu", "steps=30", "eval_every=10", "n_eval=32", "eval_batch_size=32", "batch_size=16",
                          "n_layer=2", "d_model=32", "d_mlp=64", "n_head=2", "n_ckpt=3", "warmup=5",
                          "task_kwargs={k: 3, chains: 2}", "policy=ado",
                          "policy_kwargs={start_step: 10, ignore_steps: 5, update_interval: 10}"])
    s = run(cfg, tmp_path)
    assert set(s["final"]) == {"depth0", "depth1", "depth2"}
    assert (tmp_path / "ckpt" / "step30" / "config.json").exists()
    from pdec.model_utils import load_model
    model, tok = load_model(str(tmp_path / "ckpt" / "step30"), device="cpu")
    assert model.config.use_parallel_residual and tok.decode([3]) == "="
