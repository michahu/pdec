from __future__ import annotations

import shutil
import types
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM

from pdec import concepts as C
from pdec.collect import _rev_sort_key, step_of
from pdec.extract import Program, chain_query_key, collect as extract_collect
from pdec.forward import GraphModel
from pdec.graph import (
    EdgeSampler,
    cleanup_stage3,
    config_from_json,
    config_to_json,
    count_edges,
    count_stage2_edges,
    full_config_stage1,
    to_stage2,
    to_stage3,
)
from pdec.harness import load_graph, score_semantics
from pdec.model_utils import Dims, layer_types
from pdec.olmicro_hf import (
    OlmicroConfig,
    OlmicroForCausalLM,
    build_olmicro_config,
    gdn_effective_attention,
    register_olmicro,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from pdec.prune import DEFAULTS, evaluate, train_stage
from pdec.tasks import MinimalPairTask
from pdec.transitions import init_stage1_, init_stage2_, init_stage3_


class FakeTask:
    seq_level = False
    objective = "kl"

    def __init__(self, vocab=64, T=10, seed=0):
        self.g = torch.Generator().manual_seed(seed)
        self.vocab, self.T = vocab, T

    def batch(self, bz, device):
        ids = torch.randint(0, self.vocab, (bz, self.T), generator=self.g)
        labels = ids.clone()
        labels[:, 0] = -100
        return ids.to(device), labels.to(device), torch.ones_like(ids, dtype=torch.bool).to(device), None


class FixedTask(FakeTask):
    def __init__(self, vocab=64, bz=1, T=10, seed=5):
        super().__init__(vocab, T, seed)
        self.fixed = FakeTask.batch(self, bz, "cpu")

    def batch(self, bz, device):
        return tuple(x.to(device) if x is not None else None for x in self.fixed)


class FakeTokenizer:
    eos_token_id = 0
    words = [
        "<|endoftext|>", "The", " friend", " friends", " near", " the",
        " car", " cars", " is", " are", " has", " have", ".", " The",
    ]

    def __call__(self, text):
        out, rest = [], text
        while rest:
            w = max((w for w in self.words if rest.startswith(w)), key=len)
            out.append(self.words.index(w))
            rest = rest[len(w):]
        return {"input_ids": out}

    def decode(self, ids):
        return "".join(self.words[i] for i in ids)

    def convert_ids_to_tokens(self, i):
        return self.words[int(i)] if int(i) < len(self.words) else f"tok{int(i)}"


def make_tiny_olmicro(L=5, H=4, H_kv=2, D=48, hd=16, seed=0):
    torch.manual_seed(seed)
    cfg = OlmicroConfig(
        vocab_size=64,
        hidden_size=D,
        intermediate_size=D * 2,
        num_hidden_layers=L,
        num_attention_heads=H,
        num_key_value_heads=H_kv,
        head_dim=hd,
        linear_num_key_heads=H,
        linear_num_value_heads=H,
        linear_key_head_dim=hd,
        linear_value_head_dim=hd * 2,
    )
    cfg._attn_implementation = "eager"
    m = OlmicroForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "A_log" not in n and "dt_bias" not in n:
                p.copy_(0.15 * torch.randn_like(p))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def random_binary_mask(gm, sampler, p_on=0.65, seed=0):
    g = torch.Generator().manual_seed(seed)
    sampler.sample_params.data = torch.where(torch.rand(gm.n_params, generator=g) < p_on, 1.0, -1.0)
    return sampler.sample_binary_masks(1)[0]


@pytest.fixture(scope="module", params=[4, 2], ids=["mha", "gqa"])
def olmicro_model(request):
    return make_tiny_olmicro(L=5, H=4, H_kv=request.param, D=48, hd=16, seed=0)


def test_olmicro_sizes_exact_param_counts():
    expected = {
        "275m": (275_493_760, 10, 8, 8),
        "450m": (454_166_976, 15, 8, 8),
        "810m": (810_354_816, 15, 16, 8),
        "1.4b": (1_422_110_720, 20, 16, 8),
        "2.7b": (2_688_613_632, 30, 16, 8),
    }
    for sz, (n_params, L, H, H_kv) in expected.items():
        cfg = build_olmicro_config(sz)
        assert cfg.num_hidden_layers == L
        assert cfg.num_attention_heads == H
        assert cfg.num_key_value_heads == H_kv
        assert cfg.layer_types == ["full_attention" if i % 5 == 4 else "linear_attention" for i in range(L)]
        with torch.device("meta"):
            m = OlmicroForCausalLM(cfg)
        assert sum(p.numel() for p in m.parameters()) == n_params


def test_olmicro_register_and_roundtrip():
    register_olmicro()
    m = make_tiny_olmicro(L=5, H=4, H_kv=2, D=32, hd=8, seed=1)
    save_dir = Path(__file__).resolve().parent.parent / "runs" / "_pytest_olmicro_roundtrip"
    if save_dir.exists():
        shutil.rmtree(save_dir)
    try:
        m.save_pretrained(save_dir)
        cfg2 = AutoConfig.from_pretrained(save_dir)
        assert isinstance(cfg2, OlmicroConfig)
        m2 = AutoModelForCausalLM.from_pretrained(save_dir, attn_implementation="eager").eval()
        assert isinstance(m2, OlmicroForCausalLM)
        ids = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            assert torch.allclose(m(ids).logits, m2(ids).logits, atol=1e-6)
    finally:
        if save_dir.exists():
            shutil.rmtree(save_dir)


def test_gdn_effective_attention_exact_and_causal(olmicro_model):
    torch.manual_seed(0)
    q = torch.randn(2, 12, 4, 16)
    k = torch.randn(2, 12, 4, 16)
    v = torch.randn(2, 12, 4, 32)
    g = -torch.rand(2, 12, 4)
    beta = torch.rand(2, 12, 4) * 2.0

    ref, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    rec, _ = torch_recurrent_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    M = gdn_effective_attention(q, k, g, beta, normalize=False)
    P = gdn_effective_attention(q, k, g, beta, normalize=True)

    assert (ref - rec).abs().max() < 1e-5
    assert (torch.einsum("bhij,bjhd->bihd", M, v) - ref).abs().max() < 1e-5
    assert M.triu(diagonal=1).abs().max() == 0.0
    assert (P >= 0).all() and torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-5)

    ids = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        out = olmicro_model(ids, output_attentions=True)
    assert len(out.attentions) == olmicro_model.config.num_hidden_layers
    for att in out.attentions:
        assert att.shape == (2, 4, 10, 10)
        assert (att >= 0).all() and torch.allclose(att.sum(-1), torch.ones(2, 4, 10), atol=1e-5)


def test_olmicro_stage1_real_ln_matches_hf(olmicro_model):
    dims = Dims.of(olmicro_model)
    task = FakeTask(64, T=10, seed=0)
    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(olmicro_model, gcfg, 1, ln_mode="real", G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=2, bz=4)
    ids, *_ = task.batch(4, "cpu")
    with torch.no_grad():
        ours = gm(ids, gm.all_on(4, "cpu"), gp)
        ref = olmicro_model(ids).logits
    assert (ours - ref).abs().max() < 5e-5, (ours - ref).abs().max()


def test_olmicro_stage1_linear_ln_exact_init_matches_hf(olmicro_model):
    dims = Dims.of(olmicro_model)
    T = 10
    ft = FixedTask(64, bz=1, T=T, seed=5)
    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(olmicro_model, gcfg, 1, ln_mode="linear", G=T)
    gp = gm.make_params()
    init_stage1_(gm, gp, ft, n_batches=1, bz=1)
    ids, *_ = ft.batch(1, "cpu")
    with torch.no_grad():
        ours = gm(ids, gm.all_on(1, "cpu"), gp)
        ref = olmicro_model(ids).logits
    assert (ours - ref).abs().max() < 1e-4, (ours - ref).abs().max()


@pytest.mark.parametrize("ln_mode", ["real", "linear"])
def test_olmicro_checkpoint_layers_matches(olmicro_model, ln_mode):
    dims = Dims.of(olmicro_model)
    task = FakeTask(64, T=8, seed=1)
    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(olmicro_model, gcfg, 1, ln_mode=ln_mode, G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=2, bz=2)
    ids, *_ = task.batch(2, "cpu")
    masks = torch.rand(2, gm.n_params, generator=torch.Generator().manual_seed(0))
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


@pytest.mark.parametrize("seed", [0, 1])
def test_olmicro_stage_transitions_exact(olmicro_model, seed):
    torch.manual_seed(seed)
    dims = Dims.of(olmicro_model)
    task = FakeTask(64, T=10, seed=seed)
    ids, *_ = task.batch(3, "cpu")
    gcfg1 = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)

    gm1 = GraphModel(olmicro_model, gcfg1, 1, ln_mode="linear", G=2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=3)
    with torch.no_grad():
        gp1.in_oa.add_(0.05 * torch.randn_like(gp1.in_oa))
        gp1.out_oa.add_(0.05 * torch.randn_like(gp1.out_oa))
        gp1.log_var.add_(0.1 * torch.randn_like(gp1.log_var))
    s1 = EdgeSampler(gm1.n_params, gm1.graph)
    m1 = random_binary_mask(gm1, s1, p_on=0.65, seed=seed)
    cfg1 = gm1.pruned_config(m1)

    cfg2 = to_stage2(cfg1, dims.L, dims.H)
    assert count_stage2_edges(cfg1, dims.L, dims.H) == count_edges(cfg2, 2)
    gm2 = GraphModel(olmicro_model, cfg2, 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=3)
    with torch.no_grad():
        a = gm1(ids, m1.expand(3, -1), gp1)
        b = gm2(ids, gm2.all_on(3, "cpu"), gp2)
    assert (a - b).abs().max() < 1e-4, (a - b).abs().max()

    with torch.no_grad():
        gp2.in_oa.add_(0.05 * torch.randn_like(gp2.in_oa))
        gp2.vb.add_(0.05 * torch.randn_like(gp2.vb))
    s2 = EdgeSampler(gm2.n_params, gm2.graph)
    m2 = random_binary_mask(gm2, s2, p_on=0.75, seed=seed + 10)
    cfg2p = gm2.pruned_config(m2)

    cfg3 = to_stage3(cfg2p, dims.L, dims.H, parts=("pass",))
    gm3 = GraphModel(olmicro_model, cfg3, 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    with torch.no_grad():
        a2 = gm2(ids, m2.expand(3, -1), gp2)
        b2 = gm3(ids, gm3.all_on(3, "cpu"), gp3)
    assert (a2 - b2).abs().max() < 1e-4, (a2 - b2).abs().max()

    s3 = EdgeSampler(gm3.n_params, None)
    m3 = random_binary_mask(gm3, s3, p_on=0.6, seed=seed + 20)
    cfg3p = cleanup_stage3(gm3.pruned_config(m3), dims.H, logger=lambda *a: None)
    gm3b = GraphModel(olmicro_model, cfg3p, 3, "linear", 2)
    with torch.no_grad():
        a3 = gm3(ids, m3.expand(3, -1), gp3)
        b3 = gm3b(ids, gm3b.all_on(3, "cpu"), gp3)
    assert (a3 - b3).abs().max() < 1e-4, (a3 - b3).abs().max()

    prog = Program(cfg3p, dims.H).render()
    assert "prediction = softmax(" in prog
    assert config_from_json(config_to_json(cfg3p)) == cfg3p


def test_olmicro_10layer_multihop_transitions_exact():
    m = make_tiny_olmicro(L=10, H=4, H_kv=2, D=32, hd=8, seed=2)
    dims = Dims.of(m)
    task = FakeTask(64, T=8, seed=2)
    ids, *_ = task.batch(2, "cpu")
    gcfg1 = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm1 = GraphModel(m, gcfg1, 1, "linear", 2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=1, bz=2)
    s1 = EdgeSampler(gm1.n_params, gm1.graph)
    m1 = random_binary_mask(gm1, s1, p_on=0.35, seed=7)
    cfg1 = gm1.pruned_config(m1)
    cfg2 = to_stage2(cfg1, dims.L, dims.H)
    assert count_stage2_edges(cfg1, dims.L, dims.H) == count_edges(cfg2, 2)
    gm2 = GraphModel(m, cfg2, 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=1, bz=2)
    with torch.no_grad():
        assert (gm1(ids, m1.expand(2, -1), gp1) - gm2(ids, gm2.all_on(2, "cpu"), gp2)).abs().max() < 1e-4
    s2 = EdgeSampler(gm2.n_params, gm2.graph)
    m2 = random_binary_mask(gm2, s2, p_on=0.65, seed=8)
    cfg3 = to_stage3(gm2.pruned_config(m2), dims.L, dims.H, parts=("pass",))
    gm3 = GraphModel(m, cfg3, 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    with torch.no_grad():
        assert (gm2(ids, m2.expand(2, -1), gp2) - gm3(ids, gm3.all_on(2, "cpu"), gp3)).abs().max() < 1e-4


def test_olmicro_real_to_linear_stage2_finite(olmicro_model):
    dims = Dims.of(olmicro_model)
    task = FakeTask(64, T=10, seed=4)
    ids, *_ = task.batch(4, "cpu")
    gcfg1 = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm1 = GraphModel(olmicro_model, gcfg1, 1, "real", 2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    s1 = EdgeSampler(gm1.n_params, gm1.graph)
    m1 = random_binary_mask(gm1, s1, p_on=0.8, seed=3)
    gm2 = GraphModel(olmicro_model, to_stage2(gm1.pruned_config(m1), dims.L, dims.H), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=4, bz=4)
    with torch.no_grad():
        a = gm1(ids, m1.expand(4, -1), gp1).log_softmax(-1)
        b = gm2(ids, gm2.all_on(4, "cpu"), gp2).log_softmax(-1)
    assert torch.isfinite(b).all()
    kl = (a.exp() * (a - b)).sum(-1).mean()
    assert kl < 0.5, kl


def test_olmicro_prune_train_steps_all_stages(olmicro_model):
    dims = Dims.of(olmicro_model)
    cfg = dict(DEFAULTS, max_steps=[3, 3, 3], min_steps_after_converged=[1, 1, 1], batch_size=4, n_repeat=2,
               log_every=1000, coef=[1e-2, 1e-2, 1e-2], ln_mode="real")
    task = FakeTask(64, T=8, seed=3)
    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(olmicro_model, gcfg, 1, "real", 2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=1, bz=4)
    for s in (1, 2, 3):
        sampler = EdgeSampler(gm.n_params, gm.graph, 1.0)
        lv0 = gp.log_var.detach().clone()
        train_stage(gm, gp, sampler, task, cfg, s, lambda *a: None)
        assert torch.isfinite(gp.log_var).all()
        if s >= 2:
            assert not torch.equal(lv0, gp.log_var), "log_var must update in stages 2-3 even when stage 1 was real"
        mask = sampler.sample_binary_masks(1)[0].detach()
        pruned = gm.pruned_config(mask)
        if s == 1:
            gm_next = GraphModel(olmicro_model, to_stage2(pruned, dims.L, dims.H), 2, "linear", 2)
            gp_next = gm_next.make_params()
            init_stage2_(gm_next, gp_next, gm, gp, mask, task, n_batches=1, bz=4)
        elif s == 2:
            gm_next = GraphModel(olmicro_model, to_stage3(pruned, dims.L, dims.H, parts=("pass",)), 3, "linear", 2)
            gp_next = gm_next.make_params()
            init_stage3_(gm_next, gp_next, gm, gp, mask)
        else:
            break
        gm, gp = gm_next, gp_next


def test_olmicro_attn_override_full_and_gdn(olmicro_model):
    dims = Dims.of(olmicro_model)
    task = FakeTask(64, T=8, seed=6)
    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(olmicro_model, gcfg, 1, "real", 2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task, n_batches=1, bz=2)
    ids, *_ = task.batch(2, "cpu")
    rec = {"_want": {"probs"}}
    with torch.no_grad():
        base = gm(ids, gm.all_on(2, "cpu"), gp, record=rec)
        same = gm(ids, gm.all_on(2, "cpu"), gp, attn_override={(4, 1): rec[("probs", 4)][:, 1]})
        assert torch.allclose(base, same, atol=1e-5)
        ko = torch.zeros(2, 8, 8)
        ko[:, :, 0] = 1.0
        ko_out = gm(ids, gm.all_on(2, "cpu"), gp, attn_override={(1, 2): ko})
        assert torch.isfinite(ko_out).all() and (ko_out - base).abs().max() > 1e-4


def test_olmicro_extract_and_chain_qk(olmicro_model):
    dims = Dims.of(olmicro_model)
    tok = FakeTokenizer()
    task = MinimalPairTask(
        tok,
        [("The friend near the cars", " is", " are"), ("The friends near the car", " are", " is")],
        seed=0,
    )
    gcfg1 = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm1 = GraphModel(olmicro_model, gcfg1, 1, "linear", 2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    m1 = torch.zeros(gm1.n_params)
    for k in [
        (0, "q", 0, "wte"), (0, "k", 0, "wte"), (0, "v", 0, "wte"), (0, "g", 0, "wte"),
        (4, "q", 0, "wte"), (4, "k", 0, "wte"), (4, "v", 0, "wte"), (4, "g", 0, "wte"),
        (4, "q", 1, "wte"), (4, "k", 1, "wte"), (4, "v", 1, "wte"), (4, "g", 1, "wte"),
        (4, "v", 0, "attn_output-0-0"),
        ("lm_head", "attn_output-0-0"), ("lm_head", "attn_output-4-0"), ("lm_head", "attn_output-4-1"),
    ]:
        m1[gm1.param_index[k]] = 1.0
    gm2 = GraphModel(olmicro_model, to_stage2(gm1.pruned_config(m1), dims.L, dims.H), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=4)
    m2 = gm2.all_on(1, "cpu")[0]
    gm3 = GraphModel(olmicro_model, to_stage3(gm2.pruned_config(m2), dims.L, dims.H, parts=("pass",)), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)

    ev = extract_collect(gm3, gp3, task, tok, n_batches=1, bz=2, cand_tokens=list(range(1, 12)))
    assert "L0H0" in ev["heads"] and ev["heads"]["L0H0"]["layer_type"] == "linear_attention"
    assert "L4H0" in ev["heads"] and ev["heads"]["L4H0"]["layer_type"] == "full_attention"
    assert ev["terms"]

    ids, *_ = task.batch(2, "cpu")
    rec = {"_want": {"terms"}}
    with torch.no_grad():
        gm3(ids, gm3.all_on(2, "cpu"), gp3, record=rec)
        terms, mat = rec[("terms", 4, 1)]
        ti = terms.index(("wte", "wte", "pass"))
        tids = ids[:, 1:].reshape(-1)
        Q = chain_query_key(gm3, gp3, "wte", tids, 4, 1, "q")
        K = chain_query_key(gm3, gp3, "wte", tids, 4, 1, "k")
        diag = mat[ti].diagonal(dim1=-2, dim2=-1)[:, 1:].reshape(-1)
        assert torch.allclose(diag, (Q * K).sum(-1) * gm3.lw[4].scaling, atol=1e-4)


def test_olmicro_concept_scan_and_consistency(olmicro_model):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import concept_scan as cs
    import consistency as cons

    tok = FakeTokenizer()
    task = MinimalPairTask(
        tok,
        [("The friend near the cars", " is", " are"), ("The friends near the car", " are", " is")],
        seed=0,
    )
    concepts = {"prev_token": C.prev_token, "to_bos": C.to_bos}
    P, S, M, conds, rows, R = cs.collect(olmicro_model, tok, task, n_batches=2, bz=4, concepts=concepts)
    assert P.shape[:2] == (5, 4)
    assert R.shape[:2] == (5, 4)
    assert layer_types(olmicro_model) == ["linear_attention"] * 4 + ["full_attention"]
    out = cs.scan(P, S, M, torch.ones(P.size(2), dtype=torch.bool))
    assert out["prev_token"]["mass"].shape == (5, 4)

    gm, gp, masks_fn, stage = load_graph(None, olmicro_model, task, "full")
    assert stage == 0
    mod = types.SimpleNamespace(
        SELECTORS={"L2H1": [C.prev_token, C.to_bos], "L4H0": [C.prev_token, C.to_bos]},
        ROWS="scored",
    )
    sem = score_semantics(gm, gp, task, tok, mod, n_batches=2, bz=4, masks_fn=masks_fn)
    ko = cons.knockout(gm, gp, masks_fn, task, [(2, 1), (4, 0)], n_batches=2, bz=4)
    assert "L2H1" in sem["selectors"] and "L4H0" in sem["selectors"]
    assert "L2H1" in ko and "L4H0" in ko and "all" in ko
    ev_r = evaluate(gm, gp, masks_fn, task, 2, 4)
    assert ev_r["pair_match"] == 1.0 and ev_r["pair_kl"] < 1e-5


def test_olmicro_configs_plan_and_collect_revisions():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import make_plan

    assert make_plan.resolve_model("olmicro-275m") == "allenai/olmicro-275m-base"
    assert make_plan.resolve_model("olmicro-1.4b-base") == "allenai/olmicro-1.4b-base"
    assert make_plan.resolve_model("pythia-160m") == "EleutherAI/pythia-160m"

    revs = ["main", "stage2-step0038147", "stage1-step0001000", "stage1-step0000000", "stage1-step0161186"]
    assert sorted(revs, key=_rev_sort_key) == [
        "stage1-step0000000", "stage1-step0001000", "stage1-step0161186", "stage2-step0038147", "main"
    ]
    assert step_of("stage1-step0001000") == 1000
    assert step_of("step143000") == 143000

    cfg_dir = Path(__file__).resolve().parent.parent / "configs" / "olmicro"
    for sz in ("275m", "450m", "810m", "1.4b", "2.7b"):
        p = cfg_dir / f"minimal_pairs_{sz}.yaml"
        assert p.exists(), p
        d = yaml.safe_load(p.read_text())
        assert d["model"] == f"allenai/olmicro-{sz}-base"
        assert d["ln_mode"] == "real"


def test_olmicro_tokenizers_backend_compat(tmp_path):
    import json

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoTokenizer

    from pdec.model_utils import load_model
    from pdec.olmicro_hf import OlmicroConfig, OlmicroForCausalLM, register_olmicro

    register_olmicro()
    cfg = OlmicroConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
    )
    model = OlmicroForCausalLM(cfg)
    model.save_pretrained(tmp_path)

    tok = Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "the": 2, "cat": 3}, unk_token="<unk>"))
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "<eos>", "unk_token": "<unk>"})
    )

    loaded_tok = AutoTokenizer.from_pretrained(tmp_path)
    assert loaded_tok.encode("the") == [2]
    assert loaded_tok.eos_token_id == 1

    _, tok2 = load_model(str(tmp_path), device="cpu")
    assert tok2.encode("cat") == [3]


def test_olmicro_hopper_triton_bwd_guard(monkeypatch):
    import importlib.util
    import sys
    import types

    import pdec.olmicro_hf as ohf

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "tilelang" else object())

    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="3.4.0"))
    assert ohf._fla_hopper_bwd_blocked(torch.device("cpu")) is True

    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="3.7.1"))
    assert ohf._fla_hopper_bwd_blocked(torch.device("cpu")) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="3.4.0"))
    assert ohf._fla_hopper_bwd_blocked(torch.device("cpu")) is False
