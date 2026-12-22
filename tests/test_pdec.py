import torch
import pytest
from transformers import (GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM, Olmo2Config,
                          Olmo2ForCausalLM)

from pdec.forward import GraphModel
from pdec.graph import (EdgeSampler, cleanup_stage3, config_from_json, config_to_json, count_edges,
                        count_stage2_edges, full_config_stage1, parse_path, to_stage2, to_stage3)
from pdec.extract import Program
from pdec.model_utils import Dims
from pdec.transitions import init_stage1_, init_stage2_, init_stage3_

L, H = 3, 4


class FakeTask:
    seq_level = False

    def __init__(self, vocab, T=10, seed=0):
        self.g = torch.Generator().manual_seed(seed)
        self.vocab, self.T = vocab, T

    def batch(self, bz, device):
        ids = torch.randint(0, self.vocab, (bz, self.T), generator=self.g)
        labels = ids.clone()
        labels[:, 0] = -100
        return ids.to(device), labels.to(device), torch.ones_like(ids, dtype=torch.bool).to(device), None


@pytest.fixture(scope="module", params=["gpt_neox", "llama", "olmo2"])
def model(request):
    torch.manual_seed(0)
    if request.param == "gpt_neox":
        cfg = GPTNeoXConfig(vocab_size=64, hidden_size=64, num_hidden_layers=L, num_attention_heads=H,
                            intermediate_size=128, rotary_pct=0.25, max_position_embeddings=64, use_parallel_residual=True)
        cls = GPTNeoXForCausalLM
    elif request.param == "olmo2":
        cfg = Olmo2Config(vocab_size=64, hidden_size=64, num_hidden_layers=L, num_attention_heads=H,
                          num_key_value_heads=H, intermediate_size=128, max_position_embeddings=64,
                          tie_word_embeddings=False)
        cls = Olmo2ForCausalLM
    else:
        cfg = LlamaConfig(vocab_size=64, hidden_size=64, num_hidden_layers=L, num_attention_heads=H,
                          num_key_value_heads=H, intermediate_size=128, max_position_embeddings=64,
                          tie_word_embeddings=False)
        cls = LlamaForCausalLM
    cfg._attn_implementation = "eager"
    m = cls(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layernorm" in n or "layer_norm" in n or "_norm." in n or n == "model.norm.weight":
                p.copy_(1 + 0.2 * torch.randn_like(p) if n.endswith("weight") else 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def task():
    return FakeTask(64)


def random_binary_mask(gm, sampler, p_on=0.6, seed=0):
    g = torch.Generator().manual_seed(seed)
    sampler.sample_params.data = torch.where(torch.rand(gm.n_params, generator=g) < p_on, 1.0, -1.0)
    return sampler.sample_binary_masks(1)[0]


def test_stage1_real_ln_matches_hf(model, task):
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="real", G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=2, bz=4)
    ids, *_ = task.batch(4, "cpu")
    with torch.no_grad():
        ours = gm(ids, gm.all_on(4, "cpu"), gp)
        ref = model(ids).logits
    assert (ours - ref).abs().max() < 1e-4


@pytest.mark.parametrize("ln_mode", ["real", "linear"])
def test_stage1_checkpoint_layers_matches(model, task, ln_mode):
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode=ln_mode, G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=2, bz=4)
    ids, *_ = task.batch(4, "cpu")
    masks = torch.rand(4, gm.n_params, generator=torch.Generator().manual_seed(0))
    res = []
    for ckpt in (False, True):
        gm.checkpoint_layers = ckpt
        m = masks.clone().requires_grad_(True)
        gp.zero_grad()
        out = gm(ids, m, gp)
        out.pow(2).mean().backward()
        res.append((out.detach(), m.grad.clone(), {n: p.grad.clone() for n, p in gp.named_parameters() if p.grad is not None}))
    gm.checkpoint_layers = False
    (o0, g0, p0), (o1, g1, p1) = res
    assert (o0 - o1).abs().max() < 1e-5 and (g0 - g1).abs().max() < 1e-5
    assert p0 and p0.keys() == p1.keys() and all((p0[n] - p1[n]).abs().max() < 1e-5 for n in p0)


class FixedTask(FakeTask):

    def __init__(self, vocab, bz, T=10, seed=0):
        super().__init__(vocab, T, seed)
        self.fixed = FakeTask.batch(self, bz, "cpu")

    def batch(self, bz, device):
        return tuple(x.to(device) if x is not None else None for x in self.fixed)


def test_stage1_linear_ln_at_init_matches_hf(model):
    T = 10
    t = FixedTask(64, 1, T=T, seed=5)
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=T)
    gp = gm.make_params()
    init_stage1_(gm, gp, t, n_batches=1, bz=1)
    ids, *_ = t.batch(1, "cpu")
    with torch.no_grad():
        ours = gm(ids, gm.all_on(1, "cpu"), gp)
        ref = model(ids).logits
    assert (ours - ref).abs().max() < 1e-4, (ours - ref).abs().max()


def test_extract_maps_match_stage3_forward(model, task):
    from pdec.extract import chain_query_key, chain_vector
    from pdec.graph import path_node
    torch.manual_seed(0)
    gm1 = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    m1 = gm1.all_on(1, "cpu")[0]
    gm2 = GraphModel(model, to_stage2(gm1.pruned_config(m1), L, H), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=4)
    with torch.no_grad():
        gp2.log_var.add_(0.2 * torch.randn_like(gp2.log_var))
    m2 = gm2.all_on(1, "cpu")[0]
    gm3 = GraphModel(model, to_stage3(gm2.pruned_config(m2), L, H), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    l, h = 1, 2
    ids, *_ = task.batch(2, "cpu")
    eye = torch.eye(ids.size(1))[None].expand(ids.size(0), -1, -1)
    rec = {"_want": {"acts", "terms"}}
    with torch.no_grad():
        gm3(ids, gm3.all_on(2, "cpu"), gp3, record=rec, attn_override={(l, h): eye})
        got = rec["acts"][path_node(l, h, "wte")][:, 1:]
        want = chain_vector(gm3, gp3, path_node(l, h, "wte"), ids[:, 1:].reshape(-1)).view_as(got)
        assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()
        terms, C = rec[("terms", 2, h)]
        ti = terms.index(("wte", "wte", "rot"))
        tok = ids[:, 1:].reshape(-1)
        Q, K = chain_query_key(gm3, gp3, "wte", tok, 2, h, "q"), chain_query_key(gm3, gp3, "wte", tok, 2, h, "k")
        rot = gm3.dims.rot
        diag = C[ti].diagonal(dim1=-2, dim2=-1)[:, 1:].reshape(-1)
        assert torch.allclose(diag, (Q[:, :rot] * K[:, :rot]).sum(-1) * gm3.lw[2].scaling, atol=1e-4)


def test_pruning_steps_run_all_stages(model):
    from pdec.prune import DEFAULTS, train_stage
    cfg = dict(DEFAULTS, max_steps=[3, 3, 3], min_steps_after_converged=[1, 1, 1], batch_size=4, n_repeat=2,
               log_every=1000, coef=[1e-2, 1e-2, 1e-2])
    task = FakeTask(64, seed=3)
    task.objective = "kl"
    torch.manual_seed(0)
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, "linear", 2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=1, bz=4)
    for s in (1, 2, 3):
        sampler = EdgeSampler(gm.n_params, gm.graph, 1.0)
        lv0 = gp.log_var.detach().clone()
        train_stage(gm, gp, sampler, task, cfg, s, lambda *a: None)
        assert torch.isfinite(gp.log_var).all() and not torch.equal(lv0, gp.log_var)
        mask = sampler.sample_binary_masks(1)[0].detach()
        pruned = gm.pruned_config(mask)
        if s == 1:
            gm_next = GraphModel(model, to_stage2(pruned, L, H), 2, "linear", 2)
            gp_next = gm_next.make_params()
            init_stage2_(gm_next, gp_next, gm, gp, mask, task, n_batches=1, bz=4)
        elif s == 2:
            gm_next = GraphModel(model, to_stage3(pruned, L, H), 3, "linear", 2)
            gp_next = gm_next.make_params()
            init_stage3_(gm_next, gp_next, gm, gp, mask)
        else:
            break
        gm, gp = gm_next, gp_next


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stage_transitions_are_exact(model, task, seed):
    torch.manual_seed(seed)
    ids, *_ = task.batch(4, "cpu")
    gm1 = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    with torch.no_grad():
        gp1.in_oa.add_(0.1 * torch.randn_like(gp1.in_oa))
        gp1.out_oa.add_(0.1 * torch.randn_like(gp1.out_oa))
        gp1.log_var.add_(0.2 * torch.randn_like(gp1.log_var))
    s1 = EdgeSampler(gm1.n_params, gm1.graph)
    m1 = random_binary_mask(gm1, s1, seed=seed)
    cfg1 = gm1.pruned_config(m1)

    gm2 = GraphModel(model, to_stage2(cfg1, L, H), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=4)
    with torch.no_grad():
        a = gm1(ids, m1.expand(4, -1), gp1)
        b = gm2(ids, gm2.all_on(4, "cpu"), gp2)
    assert (a - b).abs().max() < 1e-3, (a - b).abs().max()

    with torch.no_grad():
        gp2.in_oa.add_(0.1 * torch.randn_like(gp2.in_oa))
        gp2.vb.add_(0.1 * torch.randn_like(gp2.vb))
    s2 = EdgeSampler(gm2.n_params, gm2.graph)
    m2 = random_binary_mask(gm2, s2, p_on=0.7, seed=seed + 10)
    cfg2 = gm2.pruned_config(m2)
    gm3 = GraphModel(model, to_stage3(cfg2, L, H), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    with torch.no_grad():
        a = gm2(ids, m2.expand(4, -1), gp2)
        b = gm3(ids, gm3.all_on(4, "cpu"), gp3)
    assert (a - b).abs().max() < 1e-3, (a - b).abs().max()

    s3 = EdgeSampler(gm3.n_params, None)
    m3 = random_binary_mask(gm3, s3, p_on=0.5, seed=seed + 20)
    cfg3 = cleanup_stage3(gm3.pruned_config(m3), H, logger=lambda *a: None)
    gm3b = GraphModel(model, cfg3, 3, "linear", 2)
    with torch.no_grad():
        a3 = gm3(ids, m3.expand(4, -1), gp3)
        b3 = gm3b(ids, gm3b.all_on(4, "cpu"), gp3)
    assert (a3 - b3).abs().max() < 1e-4, (a3 - b3).abs().max()
    assert "prediction = softmax(" in Program(cfg3, H).render()
    assert config_from_json(config_to_json(cfg3)) == cfg3


def test_dangling_pruning_is_idempotent_and_closed(model):
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    on = torch.rand(8, gm.n_params, generator=torch.Generator().manual_seed(0)) < 0.3
    k1 = gm.graph.keep_mask(on)
    k2 = gm.graph.keep_mask(k1)
    assert torch.equal(k1, k2)
    assert not (k1 & ~on).any()


def test_attention_override_identity(model, task):
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=2, bz=4)
    ids, *_ = task.batch(4, "cpu")
    rec = {"_want": {"probs"}}
    with torch.no_grad():
        a = gm(ids, gm.all_on(4, "cpu"), gp, record=rec)
        b = gm(ids, gm.all_on(4, "cpu"), gp, attn_override={(1, 2): rec[("probs", 1)][:, 2]})
    assert torch.allclose(a, b, atol=1e-5)


def test_parse_path_and_counts(model):
    assert parse_path("attn_output-5-1-attn_output-3-2-wte") == ([(5, 1), (3, 2)], "wte")
    assert parse_path("attn_output-2-0-bias") == ([(2, 0)], "bias")
    cfg = full_config_stage1(L, H, Dims.of(model).parallel)
    expected = sum((3 * H + 1) * (1 + (H + 1) * l) for l in range(L)) + 1 + (H + 1) * L
    expected += 0 if Dims.of(model).parallel else H * L
    assert count_edges(cfg, 1) == expected == GraphModel(model, cfg, 1).n_params


@pytest.mark.parametrize("p", [0.1, 0.3, 1.0])
def test_count_stage2_edges_matches_expansion(model, p):
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    on = torch.rand(1, gm.n_params, generator=torch.Generator().manual_seed(1)) < p
    cfg = gm.pruned_config(gm.graph.keep_mask(on)[0].float())
    assert count_stage2_edges(cfg, L, H) == count_edges(to_stage2(cfg, L, H), 2)


class FakeTokenizer:
    eos_token_id = 0
    words = ["<eos>", "The", " friend", " friends", " near", " the", " car", " cars", " is", " are", " has", " have",
             ".", " The"]

    def __call__(self, text):
        out, rest = [], text
        while rest:
            w = max((w for w in self.words if rest.startswith(w)), key=len)
            out.append(self.words.index(w))
            rest = rest[len(w):]
        return {"input_ids": out}

    def decode(self, ids):
        return "".join(self.words[i] for i in ids)


def test_minimal_pair_task_and_pair_metrics(model):
    from pdec.prune import evaluate, pair_logits, task_loss
    from pdec.tasks import MinimalPairTask
    tok = FakeTokenizer()
    t = MinimalPairTask(tok, [("The friend near the cars", " is", " are"), ("The friends", " have", " has"),
                              ("The friend", " is", " is")])
    assert len(t.items) == 2 and t.n_dropped == 1 and t.objective == "pair_kl"
    ids, labels, valid, alts = t.batch(4, "cpu")
    for b in range(4):
        n = int(valid[b].sum())
        assert (labels[b] != -100).sum() == 1 and labels[b, n - 1] == ids[b, n - 1]
        assert alts[b, n - 1] != labels[b, n - 1] and (alts[b] != -100).sum() == 1
    with torch.no_grad():
        logits = model(ids).logits
    assert task_loss("pair_kl", logits, logits, labels, alts).abs() < 1e-6
    pl = pair_logits(logits, labels, alts)
    assert pl.shape == (4, 2)

    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="real", G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, t, n_batches=2, bz=4)
    r = evaluate(gm, gp, lambda b: gm.all_on(b, "cpu"), t, 2, 4)
    assert r["pair_match"] == 1.0 and r["pair_kl"] < 1e-6 and abs(r["logit_diff_recovered"] - 1) < 1e-4


def test_choose_scoring_oracle_equals_baseline(model):
    import types
    from pdec.harness import score_choice
    from pdec.tasks import MinimalPairTask
    tok = FakeTokenizer()
    t = MinimalPairTask(tok, [("The friend near the cars", " is", " are"), ("The friends", " have", " has"),
                              ("The friend", " has", " have"), ("The friends near the car", " are", " is")])
    gold = {tuple(ids): tok.decode([g]) for ids, g, b, _ in t.items}

    def choose(tokens, candidates):
        assert tokens[-1] not in candidates
        ids = tuple(tok.words.index(x) for x in tokens)
        return gold[ids], 1.0
    r = score_choice(model, t, tok, types.SimpleNamespace(choose=choose), 2, 4)
    assert r["match"] == r["oracle_grammar_baseline"]["match"] and r["coverage"] == 1.0


def test_real_ln_stage1_to_stage2_uses_measured_variances(model, task):
    torch.manual_seed(0)
    ids, *_ = task.batch(4, "cpu")
    gm1 = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="real", G=2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    s1 = EdgeSampler(gm1.n_params, gm1.graph)
    m1 = random_binary_mask(gm1, s1, p_on=0.8, seed=3)
    gm2 = GraphModel(model, to_stage2(gm1.pruned_config(m1), L, H), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=4, bz=4)
    with torch.no_grad():
        a = gm1(ids, m1.expand(4, -1), gp1).log_softmax(-1)
        b = gm2(ids, gm2.all_on(4, "cpu"), gp2).log_softmax(-1)
    assert torch.isfinite(b).all()
    kl = (a.exp() * (a - b)).sum(-1).mean()
    assert kl < 0.5, kl


def test_minimal_pair_context_moves_positions():
    from pdec.tasks import MinimalPairTask
    tok = FakeTokenizer()
    t = MinimalPairTask(tok, [("The friends", " have", " has"), ("The friend near the car", " is", " are")],
                        seed=0, n_context=(1, 3))
    ids, labels, valid, alts = t.batch(16, "cpu")
    ends = {int(valid[b].sum()) for b in range(16)}
    assert len(ends) > 2
    for b in range(16):
        n = int(valid[b].sum())
        assert labels[b, n - 1] == ids[b, n - 1] and (labels[b] != -100).sum() == 1
        assert tok.words[int(ids[b, n - 2])] in (" friends", " car")
        assert tok.words.index(".") in ids[b, :n].tolist()


def test_head_head_edge_weights(model):
    from pdec.prune import is_head_head
    gm = GraphModel(model, full_config_stage1(L, H, Dims.of(model).parallel), 1, ln_mode="linear", G=2)
    hh = [k for k in gm.param_keys if is_head_head(k)]
    assert hh and all(k[1] in ("q", "k", "v") and k[3].startswith("attn_output-") for k in hh)
    assert not any(is_head_head(k) for k in gm.param_keys if k[1] == "mlp" or k[0] == "lm_head")
    w = torch.tensor([10.0 if is_head_head(k) else 1.0 for k in gm.param_keys])
    s0, s1 = EdgeSampler(gm.n_params, gm.graph), EdgeSampler(gm.n_params, gm.graph, weights=w)
    p = torch.sigmoid(s0.sample_params.detach())
    assert torch.isclose(s0.penalty(), p.sum()) and torch.isclose(s1.penalty(), (p * w).sum())
