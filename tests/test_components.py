import random
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaForCausalLM

from pdec import concepts as C
from pdec.extract import collect as extract_collect
from pdec.extract import descriptor_masks
from pdec.forward import GraphModel
from pdec.graph import EdgeSampler, full_config_stage1, to_stage2, to_stage3
from pdec.harness import Context, load_module, score_semantics
from pdec.olmo_convert import convert_state, llama_config
from pdec.ppt.formal import annotate, k_dyck, make_pairs, partners, shuffle_dyck
from pdec.prune import DEFAULTS, train_stage
from pdec.sae import SAE
from pdec.transitions import init_stage1_, init_stage2_, init_stage3_


class _SimpleTok:
    eos_token_id = 0

    def convert_ids_to_tokens(self, i):
        return f"t{i}"

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)


def _tiny_neox(L=2, H=2, D=16, vocab=32, dtype=torch.float32):
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=vocab, hidden_size=D, num_hidden_layers=L, num_attention_heads=H,
        intermediate_size=32, rotary_pct=0.25, max_position_embeddings=64, use_parallel_residual=True,
    )
    cfg._attn_implementation = "eager"
    m = GPTNeoXForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.mark.parametrize("init_val", [-25.0, -10.0, 1.0, 10.0, 17.0, 25.0])
def test_edge_sampler_extreme_params_finite_grads(init_val):
    s = EdgeSampler(8, None, init=init_val)
    m = s.sample_masks(32)
    assert torch.isfinite(m).all()
    (m.sum() + 0.01 * s.penalty()).backward()
    assert s.sample_params.grad is not None and torch.isfinite(s.sample_params.grad).all()


def test_sae_topk_and_relu_forward_loss_and_save_load(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    for k in (4, 0):
        sae = SAE(D=16, n_features=32, scale=1.5, k=k)
        xh, f = sae(x)
        assert xh.shape == x.shape and f.shape == (32, 32)
        assert (f >= 0).all()
        if k > 0:
            assert ((f > 0).sum(-1) <= k).all()
        loss = (xh - x).pow(2).mean() + (0.0 if k else 0.1 * f.sum(-1).mean())
        loss.backward()
        assert torch.isfinite(sae.W_enc.grad).all() and torch.isfinite(sae.W_dec.grad).all()
        sae.normalize_decoder_()
        assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(32), atol=1e-5)

        ckpt = tmp_path / f"sae_k{k}.pt"
        sae.save(ckpt, k_test=k)
        loaded, meta = SAE.load(ckpt, device="cpu")
        assert meta["k_test"] == k
        with torch.no_grad():
            assert torch.allclose(sae(x)[0], loaded(x)[0], atol=1e-6)


def test_ppt_formal_generators_and_annotations():
    rng = random.Random(0)
    sd = shuffle_dyck(rng, 40, k=8, max_depth=6)
    assert len(sd) == 40
    ann_sd = annotate(sd, k=8, nested=False)
    assert (ann_sd["depth"] >= 0).all() and (ann_sd["depth"] <= 6).all()
    p_sd = partners(sd, k=8, nested=False)
    for i, j in enumerate(p_sd):
        if j >= 0:
            assert p_sd[j] == i and sd[i] % 8 == sd[j] % 8

    kd = k_dyck(rng, 40, k=8, max_depth=6)
    assert len(kd) == 40
    ann_kd = annotate(kd, k=8, nested=True)
    assert (ann_kd["depth"] >= 0).all() and (ann_kd["depth"] <= 6).all()
    for t in range(len(kd)):
        if ann_kd["depth"][t] > 0:
            assert ann_kd["top"][t] >= 0 and ann_kd["unmatched"][t, ann_kd["top"][t]]
        else:
            assert ann_kd["top"][t] == -1

    for variant in ("shuffle", "shuffle_seen", "nested", "nested_top"):
        pairs = make_pairs(variant, n=8, t_min=8, t_max=16, seed=0, k=8, max_depth=4)
        assert len(pairs) == 8
        for prefix, good, bad in pairs:
            assert good != bad and int(good.strip()) >= 8 and int(bad.strip()) >= 8


def test_olmo_convert_state_and_config():
    torch.manual_seed(0)
    D, H, F_hidden, L, V = 16, 4, 32, 2, 48
    olmo_cfg = dict(
        activation_type="swiglu", layer_norm_type="rms", layer_norm_with_affine=True,
        include_bias=False, bias_for_layer_norm=False, rope=True, alibi=False,
        block_type="sequential", n_kv_heads=None, clip_qkv=None, attention_layer_norm=False,
        scale_logits=False, weight_tying=False, multi_query_attention=None, norm_after=False,
        embedding_layer_norm=False, d_model=D, mlp_hidden_size=2 * F_hidden, n_layers=L,
        n_heads=H, embedding_size=V, max_sequence_length=64, layer_norm_eps=1e-5,
        rope_theta=10000.0, eos_token_id=0, pad_token_id=1,
    )
    lcfg = llama_config(olmo_cfg)
    assert lcfg.hidden_size == D and lcfg.intermediate_size == F_hidden and lcfg.num_hidden_layers == L

    sd = {
        "model.transformer.wte.weight": torch.randn(V, D),
        "model.transformer.ff_out.weight": torch.randn(V, D),
        "model.transformer.ln_f.weight": torch.ones(D),
    }
    for i in range(L):
        b = f"model.transformer.blocks.{i}."
        sd[b + "att_proj.weight"] = torch.randn(3 * D, D)
        sd[b + "attn_out.weight"] = torch.randn(D, D)
        sd[b + "ff_proj.weight"] = torch.randn(2 * F_hidden, D)
        sd[b + "ff_out.weight"] = torch.randn(D, F_hidden)
        sd[b + "attn_norm.weight"] = torch.ones(D)
        sd[b + "ff_norm.weight"] = torch.ones(D)

    raw_ff0 = sd["model.transformer.blocks.0.ff_proj.weight"].clone()
    converted = convert_state(dict(sd), lcfg)
    model = LlamaForCausalLM(lcfg).eval()
    model.load_state_dict(converted, strict=True)
    assert torch.equal(model.model.layers[0].mlp.up_proj.weight, raw_ff0[:F_hidden])
    assert torch.equal(model.model.layers[0].mlp.gate_proj.weight, raw_ff0[F_hidden:])
    out = model(torch.randint(0, V, (2, 8))).logits
    assert out.shape == (2, 8, V) and torch.isfinite(out).all()


def test_concepts_non_nltk_and_shim():
    tok = _SimpleTok()
    ctx = Context([0, 1, 65, 2, 66], tok)
    assert np.array_equal(C.prev_token(ctx), (ctx.offset == 1).astype(float))
    assert np.array_equal(C.to_bos(ctx), (ctx.j == 0).astype(float) + 0 * ctx.i)
    assert np.array_equal(C.uniform_prefix(ctx), np.zeros((5, 5)))
    unm = C.unmatched_open(ctx, k=64, nested=False, strength=1.0)
    assert unm[2, 0] == 1.0 and unm[2, 1] == 0.0
    bp = C.bracket_partner(ctx, k=64, nested=False, strength=1.0)
    assert bp[2, 1] == 1.0 and bp[4, 3] == 1.0
    st = C.stack_top(ctx, k=64, strength=1.0)
    assert st[1, 1] == 1.0 and st[2, 0] == 1.0 and st[4, 0] == 1.0

    shim_path = Path(__file__).resolve().parent.parent / ".claude" / "skills" / "drasp-concepts" / "concepts.py"
    shim = load_module(shim_path)
    assert shim.prev_token is C.prev_token and shim.stack_top is C.stack_top


def test_harness_r2_row_centered_global_scale():
    m = _tiny_neox()
    gm1 = GraphModel(m, full_config_stage1(2, 2), 1, "linear", G=2)
    gp1 = gm1.make_params()
    ids_a = torch.tensor([[0, 1, 2, 3, 4, 5]])
    ids_b = torch.tensor([[0, 6, 7, 8, 9, 10]])

    class _TwoBatchTask:
        seq_level = False
        objective = "kl"

        def __init__(self):
            self.n = 0

        def batch(self, bz, dev):
            ids = ids_a if self.n % 2 == 0 else ids_b
            self.n += 1
            lab = ids.clone()
            lab[:, 0] = -100
            return ids.to(dev), lab.to(dev), torch.ones_like(ids, dtype=torch.bool).to(dev), None

    task = _TwoBatchTask()
    init_stage1_(gm1, gp1, task, n_batches=2, bz=1)
    m1 = gm1.all_on(1, "cpu")[0]
    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), 2, 2), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=2, bz=1)
    m2 = gm2.all_on(1, "cpu")[0]
    gm3 = GraphModel(m, to_stage3(gm2.pruned_config(m2), 2, 2), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)

    rec_a, rec_b = {"_want": {"terms"}}, {"_want": {"terms"}}
    with torch.no_grad():
        gm3(ids_a, gm3.all_on(1, "cpu"), gp3, record=rec_a)
        gm3(ids_b, gm3.all_on(1, "cpu"), gp3, record=rec_b)
    term_tuple = rec_a[("terms", 0, 0)][0][0]
    term_name = f"L0H0|{term_tuple[0]}|{term_tuple[1]}|{term_tuple[2]}"
    Ya = rec_a[("terms", 0, 0)][1][0, 0].numpy()
    Yb = rec_b[("terms", 0, 0)][1][0, 0].numpy()

    def exact_scaled(ctx):
        return (Ya if ctx.ids[1] == 1 else Yb) / 2.5

    def sign_flipped(ctx):
        return Ya if ctx.ids[1] == 1 else -Yb

    tok = _SimpleTok()
    r_exact = score_semantics(gm3, gp3, _TwoBatchTask(), tok, types.SimpleNamespace(TERMS={term_name: exact_scaled}), 2, 1)
    assert abs(r_exact["terms"][term_name]["r2_row_centered"] - 1.0) < 1e-4
    assert abs(r_exact["terms"][term_name]["scale"] - 2.5) < 1e-3

    r_flip = score_semantics(gm3, gp3, _TwoBatchTask(), tok, types.SimpleNamespace(TERMS={term_name: sign_flipped}), 2, 1)
    assert r_flip["terms"][term_name]["r2_row_centered"] < 0.8


def test_extract_offset_r2_and_after_same_tok():
    ids = torch.tensor([[0, 5, 5, 7]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    desc, _ = descriptor_masks(ids, valid)
    assert not desc["after_same_tok"][0, 2, 2].item()
    assert desc["same_tok"][0, 2, 1].item()

    m = _tiny_neox()
    gm1 = GraphModel(m, full_config_stage1(2, 2), 1, "linear", G=2)
    gp1 = gm1.make_params()

    class _LongTask:
        seq_level = False
        objective = "kl"

        def batch(self, bz, dev):
            g = torch.Generator().manual_seed(0)
            x = torch.randint(1, 32, (bz, 22), generator=g)
            x[:, 0] = 0
            lab = x.clone()
            lab[:, 0] = -100
            return x.to(dev), lab.to(dev), torch.ones_like(x, dtype=torch.bool).to(dev), None

    task = _LongTask()
    init_stage1_(gm1, gp1, task, n_batches=1, bz=2)
    m1 = gm1.all_on(1, "cpu")[0]
    gm2 = GraphModel(m, to_stage2(gm1.pruned_config(m1), 2, 2), 2, "linear", 2)
    gp2 = gm2.make_params()
    init_stage2_(gm2, gp2, gm1, gp1, m1, task, n_batches=1, bz=2)
    m2 = gm2.all_on(1, "cpu")[0]
    gm3 = GraphModel(m, to_stage3(gm2.pruned_config(m2), 2, 2), 3, "linear", 2)
    gp3 = gm3.make_params()
    init_stage3_(gm3, gp3, gm2, gp2, m2)

    ev = extract_collect(gm3, gp3, task, _SimpleTok(), n_batches=1, bz=2, cand_tokens=list(range(1, 10)))
    r2s = [v["offset_r2"] for v in ev["terms"].values() if v["offset_r2"] is not None]
    assert r2s and all(0.0 <= r <= 1.0 for r in r2s)


def test_train_stage_zero_steps_and_bfloat16_forward():
    m_bf16 = _tiny_neox(dtype=torch.bfloat16)
    gm = GraphModel(m_bf16, full_config_stage1(2, 2), 1, "linear", G=2)
    gp = gm.make_params()
    assert gp.in_oa.dtype == torch.bfloat16 and gp.out_oa.dtype == torch.bfloat16

    class _Task:
        seq_level = False
        objective = "kl"

        def batch(self, bz, dev):
            x = torch.randint(0, 32, (bz, 6))
            lab = x.clone()
            lab[:, 0] = -100
            return x.to(dev), lab.to(dev), torch.ones_like(x, dtype=torch.bool).to(dev), None

    task = _Task()
    init_stage1_(gm, gp, task, n_batches=1, bz=2)
    ids, *_ = task.batch(2, "cpu")
    with torch.no_grad():
        out = gm(ids, gm.all_on(2, "cpu"), gp)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()

    cfg = dict(DEFAULTS, max_steps=[0, 0, 0], batch_size=4, n_repeat=2)
    sampler = EdgeSampler(gm.n_params, gm.graph)
    assert train_stage(gm, gp, sampler, task, cfg, 1, lambda *a: None) == 0


def test_concepts_multitoken_bpe_nouns(monkeypatch):
    lemmas = {
        "aunt": "aunt", "aunts": "aunt",
        "carpenter": "carpenter", "carpenters": "carpenter",
        "car": "car", "cars": "car",
        "skater": "skater", "skaters": "skater",
        "dog": "dog", "dogs": "dog",
        "driver": "driver", "drivers": "driver",
        "child": "child", "children": "child",
    }

    class _FakeWN:
        NOUN = "n"

        def morphy(self, w, pos=None):
            return lemmas.get(w)

        def synsets(self, w, pos=None):
            return [w] if w in set(lemmas.values()) else []

    class _ListTok:
        def __init__(self, toks):
            self.toks = toks

        def decode(self, ids):
            return "".join(self.toks[int(i)] for i in ids)

    monkeypatch.setattr(C, "_wn", _FakeWN())
    C._noun_number.cache_clear()
    try:
        assert C._noun_number(" dogs") == 1 and C._noun_number(" dog") == -1
        assert C._is_noun(" dog") and not C._is_noun(" the")
        assert C._noun_number("") == 0 and C._noun_number("<|endoftext|>") == 0
        assert C._noun_number(["<|endoftext|>", "", "."], 0) == 0
        assert C._noun_number(["<|endoftext|>", "", "."], 1) == 0
        assert C._noun_number(["<|endoftext|>", "", "."], 99) == 0

        toks1 = ["<|endoftext|>", "The", " a", "unts", " that", " the", " sk", "aters", " like"]
        assert C._noun_number(toks1, 2) == 1 and C._is_noun(toks1, 2)
        assert C._noun_number(toks1, 3) == 0
        assert C._noun_number(toks1, 6) == 1 and C._is_noun(toks1, 6)
        assert C._clause_subject(toks1, 2, embedded=True) is None
        assert C._clause_subject(toks1, 3, embedded=True) == 3
        assert C._clause_subject(toks1, 7, embedded=True) == 7
        assert C._clause_subject(toks1, 8, embedded=True) == 3

        ctx1 = Context(list(range(len(toks1))), _ListTok(toks1))
        cs1 = C.attend_clause_subject(ctx1)
        assert cs1[8, 3] == 1.0 and cs1[8, 7] == 0.0
        assert cs1[7, 7] == 1.0 and cs1[7, 3] == 0.0
        assert np.array_equal(C.plural_noun(ctx1), np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=float))
        assert np.array_equal(C.singular_noun(ctx1), np.zeros(len(toks1)))
        assert C.controller_number(ctx1, "plural")[8] == 1.0 and C.controller_number(ctx1, "singular")[8] == 0.0

        toks2 = ["<|endoftext|>", "The", " car", "pent", "ers", " near", " the", " dog"]
        assert C._noun_number(toks2, 2) == 1
        assert C._clause_subject(toks2, 7, embedded=True) == 4
        ctx2 = Context(list(range(len(toks2))), _ListTok(toks2))
        assert C.controller_number(ctx2, "plural")[7] == 1.0
        assert C.controller_number(ctx2, "singular")[7] == 0.0
        assert C.plural_noun(ctx2)[4] == 1.0 and C.singular_noun(ctx2)[2] == 0.0 and C.singular_noun(ctx2)[7] == 1.0
        an2 = C.attend_nouns(ctx2)
        assert an2[7, 4] == 1.0 and an2[7, 7] == 1.0 and an2[7, 2] == 0.0
        arn2 = C.attend_recent_noun(ctx2)
        assert arn2[4, 4] == 1.0 and arn2[7, 7] == 1.0

        toks3 = ["<|endoftext|>", "that", " sk", "ater", " sees", " children"]
        ctx3 = Context(list(range(len(toks3))), _ListTok(toks3))
        assert C.determiner_number(ctx3, "singular")[1] == 1.0
        assert C.irregular_plural_noun(ctx3)[5] == 1.0
    finally:
        C._noun_number.cache_clear()


def test_harness_score_semantics_fit_batches_disjoint():
    m = _tiny_neox()
    gm = GraphModel(m, full_config_stage1(2, 2), 1, "linear", G=2)
    gp = gm.make_params()
    ids_fit = torch.tensor([[0, 1, 2, 3, 4, 5]])
    ids_eval = torch.tensor([[0, 6, 7, 8, 9, 10]])

    def _make_batch(ids):
        lab = ids.clone()
        lab[:, 0] = -100
        return ids, lab, torch.ones_like(ids, dtype=torch.bool), None

    class _FixedTask:
        seq_level = False
        objective = "kl"

        def __init__(self, b):
            self.b = b

        def batch(self, bz, dev):
            return tuple(x.to(dev) if isinstance(x, torch.Tensor) else x for x in self.b)

    fit_b = _make_batch(ids_fit)
    eval_b = _make_batch(ids_eval)
    init_stage1_(gm, gp, _FixedTask(fit_b), n_batches=1, bz=1)

    rec_fit, rec_eval = {"_want": {"probs"}}, {"_want": {"probs"}}
    with torch.no_grad():
        gm(ids_fit, gm.all_on(1, "cpu"), gp, record=rec_fit)
        gm(ids_eval, gm.all_on(1, "cpu"), gp, record=rec_eval)
    P_fit = rec_fit[("probs", 0)][0, 0].clamp_min(1e-6).log().numpy()
    P_eval = rec_eval[("probs", 0)][0, 0].clamp_min(1e-6).log().numpy()

    def sel_fit_only(ctx):
        return P_fit if ctx.ids[1] == 1 else -P_eval

    def sel_eval_only(ctx):
        return -P_fit if ctx.ids[1] == 1 else P_eval

    mod = types.SimpleNamespace(SELECTORS={"L0H0": [sel_fit_only, sel_eval_only]})
    tok = _SimpleTok()

    r_insample = score_semantics(gm, gp, _FixedTask(eval_b), tok, mod, n_batches=1, bz=1)
    w_in = r_insample["selectors"]["L0H0"]["weights"]
    assert w_in["sel_eval_only"] > w_in["sel_fit_only"]

    r_disjoint = score_semantics(gm, gp, _FixedTask(eval_b), tok, mod, n_batches=1, bz=1, fit_batches=[fit_b])
    w_dis = r_disjoint["selectors"]["L0H0"]["weights"]
    assert w_dis["sel_fit_only"] > w_dis["sel_eval_only"]
    assert r_disjoint["selectors"]["L0H0"]["attn_kl"] > r_insample["selectors"]["L0H0"]["attn_kl"]
    assert r_disjoint["selectors"]["L0H0"]["attn_iou"] < r_insample["selectors"]["L0H0"]["attn_iou"]
    assert "replaced_alone" in r_disjoint["selectors"]["L0H0"]

    with pytest.raises(ValueError, match="fit_batches"):
        score_semantics(gm, gp, _FixedTask(eval_b), tok, mod, n_batches=1, bz=1, fit_batches=[])


def test_fit_readout_and_lego_early_helpers():
    root = Path(__file__).resolve().parent.parent
    fr = load_module(root / "scripts" / "fit_readout.py")
    la = load_module(root / "scripts" / "mix" / "lego_attn_early.py")

    mc = fr.mcnemar_exact(10, 3)
    assert abs(mc["p_two_sided"] - 756 / 8192) < 1e-12 and mc["net_gain"] == 7
    assert fr.mcnemar_exact(0, 0)["p_two_sided"] == 1.0

    true_w = {
        "noun_here": {"main": 0.4, "latest": 2.9, "here": 0.8, "main_after_context": -0.2,
                      "bias_after_context": 0.1, "bias": 0.9},
        "verb_here": {"main": 2.8, "latest": 0.6, "here": 0.0, "main_after_context": -0.7,
                      "bias_after_context": 0.7, "bias": 0.8},
        "pair_bias": {"does/do": 0.0, "goes/go": -0.25, "has/have": -0.75, "is/are": -1.2},
    }
    rng = random.Random(0)
    recs = []
    for _ in range(200):
        regime = rng.choice(["noun_here", "verb_here"])
        main = rng.choice([-1, 1])
        latest = rng.choice([-1, 1])
        here = rng.choice([-1, 1]) if regime == "noun_here" else 0
        ctx = rng.choice([0, 1])
        pair = rng.choice(["does/do", "goes/go", "has/have", "is/are"])
        sig = {"main": main, "latest": latest, "here": here,
               "main_after_context": main * ctx, "bias_after_context": float(ctx)}
        rec = {"sig": sig, "regime": regime, "pair": pair, "good_is_plural": (main > 0)}
        y = fr.predict_score(rec, true_w)
        rec["y_pl_minus_sg"] = y
        rec["ld_good_minus_bad"] = y if rec["good_is_plural"] else -y
        recs.append(rec)
    fitted = fr.fit_readout_weights(recs, round_digits=3)
    for k, v in true_w["noun_here"].items():
        assert abs(fitted["noun_here"][k] - v) < 1e-3
    for k, v in true_w["verb_here"].items():
        assert abs(fitted["verb_here"][k] - v) < 1e-3
    for k, v in true_w["pair_bias"].items():
        assert abs(fitted["pair_bias"][k] - v) < 1e-3
    ev = fr.evaluate_split(recs, fitted)
    assert ev["fitted"]["match"] == 1.0 and abs(ev["fitted"]["r2_pl_minus_sg"] - 1.0) < 1e-5

    mo = {
        "L3H0": {f"qval@d{d}": {"hop0.arg": 0.25, "hop0.mod": 0.05} for d in range(1, 5)},
        "L3H1": {f"qval@d{d}": {"hop0.arg": 0.40, "hop0.mod": 0.10} for d in range(1, 5)},
        "L3H2": {f"qval@d{d}": {"hop0.arg": 0.05} for d in range(1, 5)},
        "L3H3": {f"qval@d{d}": {"other": 1.0} for d in range(1, 5)},
    }
    m = la.attn_metrics(mo)
    assert m["best_head"] == "L3H1" and abs(m["best_c"] - 0.50) < 1e-4 and abs(m["sum_l3_c"] - 0.85) < 1e-4
    curves = {"skillit": {}, "uniform": {}}
    seeds = [f"s{i}" for i in range(10)]
    for s in seeds:
        curves["skillit"][s] = {1000: {"best_c": 0.46, "sum_l3_c": 0.60}, 5000: {"best_c": 0.55, "sum_l3_c": 0.75}}
        curves["uniform"][s] = {1000: {"best_c": 0.20, "sum_l3_c": 0.25}, 5000: {"best_c": 0.42, "sum_l3_c": 0.45}}
    cr = la.compare_crossings(curves, ["skillit", "uniform"], seeds, [0.40, 0.45, 0.50])
    st45 = cr["best_c"]["0.45"]["paired_sign_test"]
    assert st45["n_a_earlier"] == 10 and st45["n_b_earlier"] == 0
    assert abs(st45["p_two_sided"] - 2 / 1024) < 1e-12
    assert abs(st45["p_one_sided"] - 1 / 1024) < 1e-12
