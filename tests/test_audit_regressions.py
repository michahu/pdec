from __future__ import annotations

import json
import types

import numpy as np
import pytest
import torch
from transformers import (GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM, Olmo2Config,
                          Olmo2ForCausalLM)

from pdec import concepts as C
from pdec.extract import collect as extract_collect
from pdec.forward import GraphModel
from pdec.graph import PARTS, EdgeSampler, full_config_stage1, to_stage2, to_stage3
from pdec.harness import Context, score_semantics
from pdec.mix.ado import AdoPolicy, fit_scaling_laws
from pdec.mix.score_program import score as score_toy_program
from pdec.mix.skills import make_family
from pdec.model_utils import Dims
from pdec.olmo_convert import llama_config
from pdec.ppt.evals import formal_metrics
from pdec.ppt.formal import K as DYCK_K
from pdec.ppt.formal import annotate, partners
from pdec.ppt.heads import text_inputs
from pdec.prune import DEFAULTS, param_groups, train_stage
from pdec.sae import SAE, features_evidence, sae_replace
from pdec.tasks import MinimalPairTask
from pdec.transitions import init_stage1_, init_stage2_, init_stage3_


def _make_tiny_model(arch, L=3, H=4, D=64, vocab=64, dtype=torch.float32):
    torch.manual_seed(0)
    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(vocab_size=vocab, hidden_size=D, num_hidden_layers=L, num_attention_heads=H,
                            intermediate_size=2 * D, rotary_pct=0.25, max_position_embeddings=64,
                            use_parallel_residual=True)
        cls = GPTNeoXForCausalLM
    elif arch == "olmo2":
        cfg = Olmo2Config(vocab_size=vocab, hidden_size=D, num_hidden_layers=L, num_attention_heads=H,
                          num_key_value_heads=H, intermediate_size=2 * D, max_position_embeddings=64,
                          tie_word_embeddings=False)
        cls = Olmo2ForCausalLM
    else:
        cfg = LlamaConfig(vocab_size=vocab, hidden_size=D, num_hidden_layers=L, num_attention_heads=H,
                          num_key_value_heads=H, intermediate_size=2 * D, max_position_embeddings=64,
                          tie_word_embeddings=False)
        cls = LlamaForCausalLM
    cfg._attn_implementation = "eager"
    m = cls(cfg).to(dtype).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layernorm" in n or "layer_norm" in n or "_norm." in n or n == "model.norm.weight":
                p.copy_(1 + 0.2 * torch.randn_like(p) if n.endswith("weight") else 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class _RandTask:
    seq_level = False
    objective = "kl"

    def __init__(self, vocab=64, T=8, seed=0):
        self.g = torch.Generator().manual_seed(seed)
        self.vocab, self.T = vocab, T

    def batch(self, bz, dev):
        ids = torch.randint(1, self.vocab, (bz, self.T), generator=self.g)
        ids[:, 0] = 0
        valid = torch.ones_like(ids, dtype=torch.bool)
        if bz > 1 and self.T > 4:
            valid[0, self.T - 2:] = False
            ids[0, self.T - 2:] = 0
        lab = ids.clone()
        lab[:, 0] = -100
        lab[~valid] = -100
        return ids.to(dev), lab.to(dev), valid.to(dev), None


@pytest.mark.parametrize("arch", ["gpt_neox", "llama", "olmo2"])
def test_prune_optimizes_log_var_in_stages23_when_cfg_ln_mode_real(arch):
    L, H = 2, 2
    m = _make_tiny_model(arch, L=L, H=H, D=32, vocab=32)
    task = _RandTask(vocab=32, T=6, seed=1)
    cfg = dict(DEFAULTS, ln_mode="real", max_steps=[2, 2, 2], min_steps_after_converged=[1, 1, 1],
               batch_size=4, n_repeat=2, log_every=1000, coef=[1e-2, 1e-2, 1e-2])

    gm1 = GraphModel(m, full_config_stage1(L, H, Dims.of(m).parallel), 1, "real", G=2)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=1, bz=4)
    p1 = [p for g in param_groups(gp1, 1, cfg) for p in g["params"]]
    assert all(p is not gp1.log_var for p in p1)

    m1 = gm1.all_on(1, "cpu")[0]
    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), L, H), 2, "linear", G=2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=1, bz=4)
    p2 = [p for g in param_groups(gp2, 2, cfg) for p in g["params"]]
    assert any(p is gp2.log_var for p in p2)
    lv2_before = gp2.log_var.detach().clone()
    train_stage(gm2, gp2, EdgeSampler(gm2.n_params, gm2.graph, 1.0), task, cfg, 2, lambda *a: None)
    assert torch.isfinite(gp2.log_var).all() and not torch.equal(lv2_before, gp2.log_var)

    m2 = gm2.all_on(1, "cpu")[0]
    dims = Dims.of(m)
    parts = ("rot",) if dims.rot == dims.hd else PARTS
    gm3 = GraphModel(m, to_stage3(gm2.pruned_config(m2), L, H, parts=parts), 3, "linear", G=2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    p3 = [p for g in param_groups(gp3, 3, cfg) for p in g["params"]]
    assert any(p is gp3.log_var for p in p3)
    lv3_before = gp3.log_var.detach().clone()
    train_stage(gm3, gp3, EdgeSampler(gm3.n_params, None, 1.0), task, cfg, 3, lambda *a: None)
    assert torch.isfinite(gp3.log_var).all() and not torch.equal(lv3_before, gp3.log_var)


@pytest.mark.parametrize("arch", ["gpt_neox", "llama", "olmo2"])
def test_stage2_edge_graph_idempotent_and_pruned_config_fixpoint(arch):
    L, H = 3, 2
    m = _make_tiny_model(arch, L=L, H=H, D=32, vocab=32)
    gm1 = GraphModel(m, full_config_stage1(L, H, Dims.of(m).parallel), 1, "linear", G=2)
    on1 = torch.rand(1, gm1.n_params, generator=torch.Generator().manual_seed(11)) < 0.5
    m1 = gm1.graph.keep_mask(on1)[0].float()
    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), L, H), 2, "linear", G=2)

    on2 = torch.rand(16, gm2.n_params, generator=torch.Generator().manual_seed(12)) < 0.35
    k1 = gm2.graph.keep_mask(on2)
    k2 = gm2.graph.keep_mask(k1)
    assert torch.equal(k1, k2)
    assert not (k1 & ~on2).any()

    raw = torch.zeros(gm2.n_params)
    for i, k in enumerate(gm2.param_keys):
        if k[0] == 1 and k[1] in ("q", "k"):
            raw[i] = 1.0
    cfg_p = gm2.pruned_config(raw)
    for l in range(L):
        for h in range(H):
            assert cfg_p[l]["v"][h] == [] and cfg_p[l]["q"][h] == [] and cfg_p[l]["k"][h] == []


@pytest.mark.parametrize("arch", ["gpt_neox", "llama", "olmo2"])
def test_stage_transitions_exact_with_large_G_padding_and_rot_only_full_rope(arch):
    L, H = 3, 2
    m = _make_tiny_model(arch, L=L, H=H, D=32, vocab=32)
    dims = Dims.of(m)
    task = _RandTask(vocab=32, T=6, seed=7)
    gm1 = GraphModel(m, full_config_stage1(L, H, dims.parallel), 1, "linear", G=8)
    gp1 = gm1.make_params()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=4)
    on1 = torch.rand(1, gm1.n_params, generator=torch.Generator().manual_seed(21)) < 0.45
    m1 = gm1.graph.keep_mask(on1)[0].float()

    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), L, H), 2, "linear", G=8)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=4)

    ids_long = torch.randint(0, 32, (4, 12), generator=torch.Generator().manual_seed(22))
    with torch.no_grad():
        d12 = (gm1(ids_long, m1.expand(4, -1), gp1) - gm2(ids_long, gm2.all_on(4, "cpu"), gp2)).abs().max().item()
    assert d12 < 1e-4, d12

    on2 = torch.rand(1, gm2.n_params, generator=torch.Generator().manual_seed(23)) < 0.5
    m2 = gm2.graph.keep_mask(on2)[0].float()
    parts = ("rot",) if dims.rot == dims.hd else PARTS
    cfg3 = to_stage3(gm2.pruned_config(m2), L, H, parts=parts)
    if dims.rot == dims.hd:
        assert all(t[2] == "rot" for l in range(L) for h in range(H) for t in cfg3[l]["qk"][h])
    gm3 = GraphModel(m, cfg3, 3, "linear", G=8)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    with torch.no_grad():
        d23 = (gm2(ids_long, m2.expand(4, -1), gp2) - gm3(ids_long, gm3.all_on(4, "cpu"), gp3)).abs().max().item()
    assert d23 < 1e-4, d23


def test_harness_score_semantics_zero_weight_neginf_and_empty_qmask_batch():
    m = _make_tiny_model("gpt_neox", L=2, H=2, D=16, vocab=32)
    gm = GraphModel(m, full_config_stage1(2, 2), 1, "linear", G=2)
    gp = gm.make_params()

    class _TwoBatchTask:
        seq_level = False
        objective = "kl"

        def __init__(self):
            self.n = 0

        def batch(self, bz, dev):
            x = torch.tensor([[0, 1, 2, 3, 4]] if self.n % 2 == 0 else [[0, 5, 6, 7, 8]], device=dev)
            self.n += 1
            lab = x.clone()
            lab[:, 0] = -100
            return x, lab, torch.ones_like(x, dtype=torch.bool), None

    class _Tok:
        def decode(self, ids):
            return str(int(ids[0]))

    init_stage1_(gm, gp, _TwoBatchTask(), n_batches=2, bz=1)

    rec = {"_want": {"probs"}}
    with torch.no_grad():
        gm(torch.tensor([[0, 1, 2, 3, 4]]), gm.all_on(1, "cpu"), gp, record=rec)
    P0 = rec[("probs", 0)][0, 0].clamp_min(1e-6).log().numpy()

    def neginf_bos(ctx):
        return np.where(ctx.j == 0, 0.0, -np.inf)

    def match_head(ctx):
        return P0

    mod = types.SimpleNamespace(SELECTORS={"L0H0": [neginf_bos, match_head]})
    r = score_semantics(gm, gp, _TwoBatchTask(), _Tok(), mod, n_batches=1, bz=1)
    sel = r["selectors"]["L0H0"]
    assert sel["weights"]["neginf_bos"] == 0
    assert np.isfinite(sel["attn_iou"]) and np.isfinite(sel["attn_kl"])
    assert abs(sel["replaced_alone"]["kl_div"] - r["graph_without_surrogates"]["kl_div"]) < 1e-4

    def half_specified(ctx):
        return P0 if ctx.ids[1] == 1 else np.full((ctx.T, ctx.T), np.nan)

    r2 = score_semantics(gm, gp, _TwoBatchTask(), _Tok(),
                         types.SimpleNamespace(SELECTORS={"L0H0": half_specified}), n_batches=2, bz=1)
    s2 = r2["selectors"]["L0H0"]
    assert np.isfinite(s2["attn_iou"]) and np.isfinite(s2["attn_kl"])
    assert abs(s2["rows_specified"] - 0.5) < 1e-6


def test_bracket_concepts_ignore_bos_and_non_brackets():
    class _Tok:
        def __init__(self, toks):
            self.toks = toks

        def decode(self, ids):
            return "".join(self.toks[int(i)] for i in ids)

    toks1 = ["<|endoftext|>", " 1", " 65"]
    ctx1 = Context([0, 1, 2], _Tok(toks1))
    st1 = C.stack_top(ctx1, k=64, strength=1.0)
    assert st1[1, 1] == 1.0 and st1[2].sum() == 0.0

    toks2 = ["<|endoftext|>", " 64"]
    ctx2 = Context([0, 1], _Tok(toks2))
    assert C.bracket_partner(ctx2, k=64, strength=1.0)[1].sum() == 0.0
    assert C.bracket_partner(ctx2, k=64, nested=True, strength=1.0)[1].sum() == 0.0

    toks3 = [" 0", " foo", " 64"]
    ctx3 = Context([0, 1, 2], _Tok(toks3))
    assert C.unmatched_open(ctx3, k=64, strength=1.0)[2].sum() == 0.0
    assert C.bracket_partner(ctx3, k=64, strength=1.0)[2, 0] == 1.0

    assert partners([-1, 0, -1, 64], k=64, nested=True).tolist() == [-1, 3, -1, 1]
    ann = annotate([-1, 0, -1, 64], k=64, nested=True)
    assert ann["depth"].tolist() == [0, 1, 1, 0]
    assert ann["top"].tolist() == [-1, 1, 1, -1]


def test_ppt_heads_induction_excludes_self_and_future():
    _, D, _, _ = text_inputs([[0, 5, 5, 7, 5, 8]], T=6, n=1)
    assert not D["induction"][0, 2, 2].item()
    assert D["induction"][0, 4, 2].item()
    assert D["induction"][0, 4, 3].item()
    assert not D["induction"][0, 1, 5].item()


def test_ppt_evals_formal_metrics_nested_uses_stack_top():
    k = DYCK_K
    seq = [0, 1, 1 + k, 0 + k]

    class _FakeTok:
        def __call__(self, s):
            return {"input_ids": [int(x) for x in s.strip().split()]}

    class _ConstantLogitsModel(torch.nn.Module):
        def __init__(self, target_tok):
            super().__init__()
            self.target_tok = target_tok
            self.p = torch.nn.Parameter(torch.zeros(1))

        @property
        def device(self):
            return self.p.device

        def forward(self, ids):
            B, T = ids.shape
            logits = torch.full((B, T, 2 * k), -20.0, device=ids.device)
            logits[:, :, self.target_tok] = 20.0
            return types.SimpleNamespace(logits=logits)

    tok = _FakeTok()
    streams = {"nested": ([seq], [seq]), "shuffle": ([seq], [seq])}
    res = formal_metrics(_ConstantLogitsModel(0 + k), streams, tok, bz=1, bos=False)
    assert abs(res["shuffle"]["legal_close"] - 1.0) < 1e-4
    assert abs(res["nested"]["legal_close"] - 2 / 3) < 1e-4


def test_sae_total_attribution_exact_excludes_bos_and_handles_bf16(tmp_path, monkeypatch):
    m = _make_tiny_model("gpt_neox", L=3, H=2, D=16, vocab=32)
    g3 = {
        0: {"q": {0: [], 1: []}, "k": {0: [], 1: []}, "v": {0: [], 1: []}, "mlp": ["wte"], "qk": {0: [], 1: []}},
        1: {"q": {0: [], 1: []}, "k": {0: [], 1: []}, "v": {0: [], 1: []}, "mlp": [], "qk": {0: [], 1: []}},
        2: {"q": {0: [], 1: []}, "k": {0: [], 1: []}, "v": {0: [], 1: []}, "mlp": ["mlp-0"], "qk": {0: [], 1: []}},
        "lm_head": ["mlp-2"],
    }
    gm = GraphModel(m, g3, 3, "linear", G=2)
    gp = gm.make_params()
    sae_dir = tmp_path / "sae"
    sae_dir.mkdir()
    torch.manual_seed(0)
    saes = {l: SAE(16, 32, scale=1.0, k=8).eval() for l in (0, 2)}
    for l, s in saes.items():
        for p in s.parameters():
            p.requires_grad_(False)
        s.save(sae_dir / f"sae_l{l}.pt", layer=l)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "args.json").write_text(json.dumps({"model": "fake", "revision": None, "task": "synth",
                                                   "task_kwargs": {}, "objective": "kl", "dtype": "float32"}))
    from pdec.graph import config_to_json
    (run_dir / "stage3.json").write_text(json.dumps({"stage": 3, "ln_mode": "linear",
                                                     "config_full": config_to_json(g3),
                                                     "config_pruned": config_to_json(g3)}))
    gp.save(run_dir / "stage3.pt")

    fixed_ids = torch.tensor([[0, 3, 5, 7, 9, 11], [0, 4, 6, 8, 10, 12]])
    fixed_lab = fixed_ids.clone()
    fixed_lab[:, 0] = -100
    fixed_valid = torch.ones_like(fixed_ids, dtype=torch.bool)

    class _FakeTask:
        name = "synth_test"
        objective = "kl"
        seq_level = False

        def batch(self, bz, dev):
            return fixed_ids.to(dev), fixed_lab.to(dev), fixed_valid.to(dev), None

    class _FakeTok:
        eos_token_id = 0

        def decode(self, ids):
            return " ".join(f"t{int(i)}" for i in ids)

    ys = {}

    def _cap(l):
        def fn(y):
            y.retain_grad()
            ys[l] = y
            return y
        return fn

    with torch.enable_grad():
        logits = gm(fixed_ids, gm.all_on(2, "cpu"), gp, mlp_override={0: _cap(0), 2: _cap(2)})
        sel = fixed_lab[:, 1:] != -100
        metric = logits[:, :-1][sel].log_softmax(-1).gather(-1, fixed_lab[:, 1:][sel][:, None]).sum()
        g0_y, g2_y = torch.autograd.grad(metric, [ys[0], ys[2]])
    f0 = saes[0].encode(ys[0].detach())
    true_attr0 = ((f0 * (g0_y @ (saes[0].scale * saes[0].W_dec)))[:, 1:]).sum((0, 1)) / 2.0

    import pdec.sae as sae_mod
    import pdec.tasks as tasks_mod
    monkeypatch.setattr(sae_mod, "load_model", lambda *a, **kw: (m, _FakeTok()))
    monkeypatch.setattr(tasks_mod, "make_task", lambda *a, **kw: _FakeTask())

    out_total = tmp_path / "out_total"
    args = types.SimpleNamespace(
        run=str(run_dir), model=None, revision=None, task=None, sae=str(sae_dir),
        top=32, n_batches=1, batch_size=2, corpus_batches=1, out=str(out_total),
        device="cpu", attr="total",
    )
    features_evidence(args)
    fj = json.loads((out_total / "features.json").read_text())
    got_attr0 = {r["feature"]: r["attribution"] for r in fj["layers"]["0"]["features"]}
    assert sum(abs(v) for v in got_attr0.values()) > 0.0
    for i in range(32):
        assert abs(got_attr0[i] - true_attr0[i].item()) < 1e-4

    out_direct = tmp_path / "out_direct"
    args.out, args.attr = str(out_direct), "direct"
    features_evidence(args)
    fj_d = json.loads((out_direct / "features.json").read_text())
    assert all(r["attribution_abs"] == 0.0 for r in fj_d["layers"]["0"]["features"])
    assert any(r["attribution_abs"] > 0.0 for r in fj_d["layers"]["2"]["features"])

    y_bf16 = torch.randn(2, 6, 16, dtype=torch.bfloat16)
    y_out = sae_replace(saes[0])(y_bf16)
    assert y_out.dtype == torch.bfloat16 and torch.equal(y_out[:, :1], y_bf16[:, :1])


def test_minimal_pair_task_no_bos_duplication_on_bos_adding_tokenizer():
    class _BosAddingTok:
        eos_token_id = 0
        vocab = {"<bos>": 0, "The": 1, " dog": 2, " is": 3, " are": 4, ".": 5, " The": 6}

        def __call__(self, text, add_special_tokens=True):
            ids = []
            rest = text
            while rest:
                w = max((k for k in self.vocab if rest.startswith(k)), key=len)
                ids.append(self.vocab[w])
                rest = rest[len(w):]
            if add_special_tokens:
                ids = [0] + ids
            return {"input_ids": ids}

    tok = _BosAddingTok()
    t = MinimalPairTask(tok, [("The dog", " is", " are")], bos=True, n_context=(1, 1))
    assert len(t.items) == 1 and t.n_dropped == 0
    assert t.items[0][0] == [0, 1, 2] and t.items[0][1] == 3 and t.items[0][2] == 4
    ids, labels, valid, alts = t.batch(2, "cpu")
    assert (ids[:, 0] == 0).all() and (ids[:, 1] != 0).all()


def test_extract_logit_measure_matches_alts_with_kl_objective():
    m = _make_tiny_model("gpt_neox", L=2, H=2, D=16, vocab=32)
    gm1 = GraphModel(m, full_config_stage1(2, 2), 1, "linear", G=2)
    gp1 = gm1.make_params()

    class _PairWithKL:
        seq_level = False
        objective = "kl"

        def batch(self, bz, dev):
            ids = torch.tensor([[0, 1, 2, 3, 4]] * bz, device=dev)
            lab = torch.full_like(ids, -100)
            lab[:, -1] = 4
            alts = torch.full_like(ids, -100)
            alts[:, -1] = 5
            return ids, lab, torch.ones_like(ids, dtype=torch.bool), alts

    class _Tok:
        def convert_ids_to_tokens(self, i):
            return f"t{i}"

    task = _PairWithKL()
    init_stage1_(gm1, gp1, task, n_batches=1, bz=2)
    m1 = gm1.all_on(1, "cpu")[0]
    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), 2, 2), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=1, bz=2)
    m2 = gm2.all_on(1, "cpu")[0]
    gm3 = GraphModel(m, to_stage3(gm2.pruned_config(m2), 2, 2), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)
    ev = extract_collect(gm3, gp3, task, _Tok(), n_batches=1, bz=2, cand_tokens=[1, 2, 3])
    assert ev["logit_measure"] == "logit difference good - bad"


def test_olmo_convert_accepts_explicit_mha_fields():
    base = dict(
        activation_type="swiglu", layer_norm_type="rms", layer_norm_with_affine=True,
        include_bias=False, bias_for_layer_norm=False, rope=True, alibi=False,
        block_type="sequential", n_kv_heads=4, clip_qkv=None, attention_layer_norm=False,
        scale_logits=False, weight_tying=False, multi_query_attention=False, norm_after=False,
        embedding_layer_norm=False, d_model=16, mlp_hidden_size=64, n_layers=2,
        n_heads=4, embedding_size=48, max_sequence_length=64, layer_norm_eps=1e-5,
        rope_theta=10000.0, eos_token_id=0, pad_token_id=1,
    )
    cfg = llama_config(base)
    assert cfg.num_key_value_heads == 4
    with pytest.raises(AssertionError):
        llama_config({**base, "n_kv_heads": 2})
    with pytest.raises(AssertionError):
        llama_config({**base, "multi_query_attention": True})


def test_ado_zero_counts_and_score_program_multitoken():
    n_T = np.array([0.0, 0.0, 10.0, 20.0, 40.0, 80.0])
    L = np.array([[2.0, 2.0, 1.5, 1.2, 0.9, 0.7]])
    p = fit_scaling_laws(n_T, L, alpha_max=2.0, a_max=20, e_min=-12, steps=50)
    assert np.isfinite(p).all()

    pol = AdoPolicy(2, prior=[1.0, 0.0], start_step=1, ignore_steps=0, update_interval=1,
                    use_same_step_size=False, fit_stride=1)
    pol.params = np.array([[2.0, -4.0, 0.5], [2.0, -4.0, 0.5]])
    pol.update(0, np.array([1.0, np.nan]), np.array([16, 0]))
    pol.update(1, np.array([0.9, np.nan]), np.array([16, 0]))
    assert np.isfinite(pol.weights()).all() and np.isclose(pol.weights().sum(), 1.0)

    fam = make_family("lego", k=3, lookup=True)
    ids, mask = fam.sample(0, 4, np.random.default_rng(0))
    assert (mask.sum(1) == 2).all()
    m = _make_tiny_model("gpt_neox", L=1, H=2, D=16, vocab=len(fam.vocab))
    mod = types.SimpleNamespace(predict=lambda toks: ["val"] * len(toks))
    r = score_toy_program(m, fam, mod, 0, ids, mask)
    assert 0.0 <= r["match"] <= 1.0 and 0.0 <= r["task"] <= 1.0
