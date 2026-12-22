from __future__ import annotations

import gzip
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from pdec import concepts as C
from pdec.olmicro_hf import (
    MODEL_SIZES,
    OlmicroConfig,
    OlmicroForCausalLM,
    build_olmicro_config,
    gdn_effective_attention,
    register_olmicro,
    torch_chunk_gated_delta_rule,
)
from pdec.ppt.evals import formal_metrics, formal_streams, pair_metrics, seq_logprobs
from pdec.ppt.formal import DyckTask, annotate, dyck_symbol_ids, encode_dyck_seq, shuffle_dyck
from pdec.ppt.heads import descriptor_masses, drift, dyck_inputs, head_weights, importance, pair_batch

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


loss_gap = _load_script("ppt_loss_gap", "scripts/ppt/loss_gap.py")
ppt_knockouts = _load_script("ppt_knockouts", "scripts/ppt/ppt_knockouts.py")
ppt_mass_loss = _load_script("ppt_mass_loss", "scripts/ppt/ppt_mass_loss.py")
prepare_data = _load_script("olmicro_prepare_data", "scripts/olmicro_ppt/prepare_data.py")
train_ppt = _load_script("olmicro_train_ppt", "scripts/olmicro_ppt/train_ppt.py")
transfer_init = _load_script("olmicro_transfer_init", "scripts/olmicro_ppt/transfer_init.py")


class _MockTokenizer:

    def __init__(self, mode: str = "direct_int", vocab_size: int = 256):
        self.mode = mode
        self.vocab_size = vocab_size
        self.eos_token_id = vocab_size - 1
        self.pad_token_id = vocab_size - 2
        self.bos_token_id = None
        self.unk_token_id = vocab_size - 3
        self._id_to_str: dict[int, str] = {}
        self._str_to_id: dict[str, int] = {}

        if mode == "space_int":
            for i in range(128):
                tok = f" {i}"
                self._id_to_str[i] = tok
                self._str_to_id[tok] = i
                self._str_to_id[str(i)] = i
        elif mode == "direct_int":
            self._space_id = vocab_size - 4
            self._id_to_str[self._space_id] = " "
            self._str_to_id[" "] = self._space_id
            for i in range(128):
                self._id_to_str[i] = str(i)
                self._str_to_id[str(i)] = i
        else:
            for i in range(vocab_size):
                self._id_to_str[i] = f"t{i}"
                self._str_to_id[f"t{i}"] = i

    def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int | None = None):
        if self.mode == "space_int":
            if text in self._str_to_id:
                ids = [self._str_to_id[text]]
            else:
                parts = text.split(" ")
                ids = [self._str_to_id.get(p, 0) for p in parts if p]
        elif self.mode == "direct_int":
            ids = []
            i = 0
            while i < len(text):
                if text[i] == " ":
                    ids.append(self._space_id)
                    i += 1
                else:
                    j = i
                    while j < len(text) and text[j] != " ":
                        j += 1
                    w = text[i:j]
                    ids.append(self._str_to_id.get(w, hash(w) % 100))
                    i = j
        else:
            ids = [hash(w) % (self.vocab_size - 4) for w in text.split()] or [0]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = False):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self._id_to_str.get(int(i), f"<{i}>") for i in ids)

    def get_vocab(self):
        return dict(self._str_to_id)

    def save_pretrained(self, out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "mock_tokenizer.json").write_text(json.dumps({"mode": self.mode, "vocab_size": self.vocab_size}))


def _tiny_olmicro_config(vocab_size: int = 160) -> OlmicroConfig:
    return OlmicroConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        pad_token_id=vocab_size - 2,
        eos_token_id=vocab_size - 1,
        bos_token_id=None,
    )


def test_olmicro_exact_parameter_counts_and_layer_types():
    expected = {
        "275m": (275_493_760, 211_268_480),
        "450m": (454_166_976, 377_096_640),
        "810m": (810_354_816, 707_594_368),
        "1.4b": (1_422_110_720, 1_293_660_160),
        "2.7b": (2_688_613_632, 2_534_472_960),
    }
    for size, (exp_tot, exp_non_emb) in expected.items():
        cfg = build_olmicro_config(size)
        with torch.device("meta"):
            model = OlmicroForCausalLM(cfg)
        tot = sum(p.numel() for p in model.parameters())
        non_emb = tot - model.model.embed_tokens.weight.numel()
        assert tot == exp_tot, (size, tot, exp_tot)
        assert non_emb == exp_non_emb, (size, non_emb, exp_non_emb)
        assert cfg.layer_types == [
            "full_attention" if i % 5 == 4 else "linear_attention" for i in range(MODEL_SIZES[size].n_layers)
        ]


def test_gdn_effective_attention_matches_chunk_rule():
    torch.manual_seed(7)
    B, T, H, dk, dv = 2, 19, 3, 8, 16
    q = torch.randn(B, T, H, dk)
    k = torch.randn(B, T, H, dk)
    v = torch.randn(B, T, H, dv)
    g = -torch.rand(B, T, H) * 0.4
    beta = torch.rand(B, T, H) * 2.0

    y_chunk, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    M = gdn_effective_attention(q, k, g, beta, use_qk_l2norm=True, normalize=False)
    y_eff = torch.einsum("bhts,bshd->bthd", M, v)
    assert (y_chunk - y_eff).abs().max().item() < 1e-5

    M_norm = gdn_effective_attention(q, k, g, beta, use_qk_l2norm=True, normalize=True)
    assert M_norm.shape == (B, H, T, T)
    assert torch.allclose(M_norm.sum(dim=-1), torch.ones(B, H, T), atol=1e-5)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert M_norm[:, :, upper].abs().max().item() == 0.0


@pytest.mark.parametrize("mode", ["space_int", "direct_int", "offset_id"])
def test_shuffle_dyck_generation_and_tokenizer_modes(mode, tmp_path):
    tok = _MockTokenizer(mode=mode, vocab_size=256)
    sym_ids, detected = dyck_symbol_ids(tok, k=64)
    assert detected == mode
    assert len(sym_ids) == 128 and len(set(sym_ids)) == 128

    seq = shuffle_dyck(random.Random(11), 64, k=64, p_open=0.51, max_depth=8)
    ids = encode_dyck_seq(tok, seq, k=64)
    assert len(ids) == len(seq)

    task = DyckTask(tok, variant="shuffle", n=40, t_min=16, t_max=32, seed=0, bos=False)
    assert len(task.items) == 40 and task.n_dropped == 0
    assert all(g != b for _, g, b, _ in task.items)

    if mode in ("space_int", "direct_int"):
        class _Ctx:
            def __init__(self, tok_ids):
                self.tokens = [tok.decode([i]) for i in tok_ids]
                self.T = len(tok_ids)

        ann = annotate(seq, k=64, nested=False)
        assert ((C.unmatched_open(_Ctx(ids)) > 0) == ann["unmatched"]).all()

    sd_dir = tmp_path / f"sd_{mode}"
    rd_dir = tmp_path / f"rd_{mode}"
    m_sd = prepare_data.build_formal_dataset(
        kind="shuff_dyck", tokenizer=tok, out_dir=sd_dir, n_seq=12, seq_len=32, recipe="release", seed=0
    )
    m_rd = prepare_data.build_formal_dataset(
        kind="rand", tokenizer=tok, out_dir=rd_dir, n_seq=12, seq_len=32, recipe="release", seed=0
    )
    assert m_sd["encoding_mode"] == mode and m_rd["encoding_mode"] == mode
    arr_sd = np.memmap(sd_dir / "tokens.bin", dtype=np.uint32, mode="r", shape=(12, 32))
    assert arr_sd.max() < tok.vocab_size

    c4_gz = tmp_path / "c4_sample.jsonl.gz"
    with gzip.open(c4_gz, "wt") as fh:
        for idx in range(30):
            fh.write(json.dumps({"text": " ".join(str((idx + j) % 64) for j in range(40))}) + "\n")
    c4_dir = tmp_path / f"c4_{mode}"
    m_c4 = prepare_data.build_c4_dataset(files=[c4_gz], tokenizer=tok, out_dir=c4_dir, n_seq=10, seq_len=32)
    assert m_c4["n_seq"] == 10 and (c4_dir / "tokens.bin").exists()


def test_transfer_init_all_seven_arms(tmp_path):
    register_olmicro()
    cfg = _tiny_olmicro_config(vocab_size=160)

    torch.manual_seed(101)
    sd_model = OlmicroForCausalLM(cfg)
    with torch.no_grad():
        for p in sd_model.parameters():
            p.add_(1.5)
    sd_dir = tmp_path / "shuff_dyck500_ckpt"
    sd_model.save_pretrained(sd_dir, safe_serialization=True)
    sd_state = {k: v.clone() for k, v in sd_model.state_dict().items()}

    torch.manual_seed(202)
    rd_model = OlmicroForCausalLM(cfg)
    with torch.no_grad():
        for p in rd_model.parameters():
            p.sub_(1.5)
    rd_dir = tmp_path / "rand500_ckpt"
    rd_model.save_pretrained(rd_dir, safe_serialization=True)
    rd_state = {k: v.clone() for k, v in rd_model.state_dict().items()}

    c4_dir = tmp_path / "c4_only_step0"
    transfer_init.build_transfer_init(
        src="none", out=c4_dir, groups=[], seed=0, config=cfg, dtype=torch.float32, arm="c4_only"
    )
    c4_state = {k: v.clone() for k, v in AutoModelForCausalLM.from_pretrained(c4_dir, dtype=torch.float32).state_dict().items()}

    group_counts = {g: 0 for g in transfer_init.ALL_GROUPS}
    for k in c4_state:
        g = transfer_init.classify_olmicro_param(k)
        group_counts[g] += 1
    assert all(v > 0 for v in group_counts.values()), group_counts

    expected_arms = [
        ("c4_only", "none", set(), None),
        ("shuff_dyck500_c4", sd_dir, set(transfer_init.ALL_GROUPS), sd_state),
        ("r_sd500_blocks", sd_dir, {"deltanet", "attn", "mlp", "ln"}, sd_state),
        ("r_sd500_mlp", sd_dir, {"mlp"}, sd_state),
        ("r_sd500_deltanet", sd_dir, {"deltanet"}, sd_state),
        ("r_sd500_attn", sd_dir, {"attn"}, sd_state),
        ("rand500_c4", rd_dir, set(transfer_init.ALL_GROUPS), rd_state),
    ]
    assert {a for a, *_ in expected_arms} == set(transfer_init.ARM_GROUPS)

    for arm, src, expected_transferred, ref_src_state in expected_arms:
        out_dir = tmp_path / f"init_{arm}"
        groups = transfer_init.resolve_groups(arm=arm)
        meta = transfer_init.build_transfer_init(
            src=src,
            out=out_dir,
            groups=groups,
            seed=0,
            config=cfg,
            compare=c4_dir,
            dtype=torch.float32,
            arm=arm,
        )
        loaded = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.float32).state_dict()
        for k, tensor in loaded.items():
            g = transfer_init.classify_olmicro_param(k)
            if g in expected_transferred:
                assert torch.equal(tensor, ref_src_state[k]), f"{arm}: transferred param {k} ({g}) mismatch"
            else:
                assert torch.equal(tensor, c4_state[k]), f"{arm}: untransferred param {k} ({g}) mismatch"
        assert meta["transferred_params"] + meta["kept_params"] == meta["total_params"]
        for g in transfer_init.ALL_GROUPS:
            if g in expected_transferred:
                assert meta["transferred_per_group"][g] > 0 and meta["kept_per_group"][g] == 0
            else:
                assert meta["transferred_per_group"][g] == 0 and meta["kept_per_group"][g] > 0

    with pytest.raises(AssertionError):
        transfer_init.build_transfer_init(
            src=sd_dir,
            out=tmp_path / "bad_seed",
            groups=["deltanet"],
            seed=99,
            config=cfg,
            compare=c4_dir,
            dtype=torch.float32,
        )


def test_cpu_smoke_training_checkpoint_reload_and_ppt_evals_heads(tmp_path):
    register_olmicro()
    tok = _MockTokenizer(mode="direct_int", vocab_size=160)
    cfg = _tiny_olmicro_config(vocab_size=160)

    sd_data = tmp_path / "data_sd"
    c4_data = tmp_path / "data_c4"
    prepare_data.build_formal_dataset(
        kind="shuff_dyck", tokenizer=tok, out_dir=sd_data, n_seq=32, seq_len=32, recipe="release", seed=0, k=32
    )
    prepare_data.build_formal_dataset(
        kind="rand", tokenizer=tok, out_dir=c4_data, n_seq=32, seq_len=32, recipe="release", seed=1, k=32
    )

    s1_cfg = dict(
        train_ppt.DEFAULTS,
        stage="formal",
        seed=0,
        max_steps=3,
        global_batch_size=4,
        micro_batch_size=2,
        seq_len=32,
        lr=3e-3,
        warmup_steps=1,
        dtype="float32",
        log_every=1,
        tokenizer=None,
    )
    s1_out = tmp_path / "runs" / "olmicro" / "shuff_dyck3" / "s0"
    s1_sum = train_ppt.train(
        s1_cfg, data_dir=sd_data, out_dir=s1_out, init_from="none", model_config=cfg, tokenizer=tok, device_override="cpu"
    )
    assert s1_sum["saved_steps"] == [0, 3]
    assert (s1_out / "ckpt" / "step0" / "config.json").exists()
    assert (s1_out / "ckpt" / "step3" / "config.json").exists()
    assert (s1_out / "trainer_state.json").exists()
    assert np.isfinite(s1_sum["final_loss"])

    m0 = AutoModelForCausalLM.from_pretrained(s1_out / "ckpt" / "step0", dtype=torch.float32).eval()
    m3 = AutoModelForCausalLM.from_pretrained(s1_out / "ckpt" / "step3", dtype=torch.float32).eval()
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        l0 = m0(x).logits
        l3 = m3(x).logits
    assert torch.isfinite(l3).all()
    assert (l0 - l3).abs().max().item() > 1e-4

    xfer_dir = tmp_path / "runs" / "olmicro" / "r_sd500_deltanet" / "s0" / "init"
    transfer_init.build_transfer_init(
        src=s1_out / "ckpt" / "step3",
        out=xfer_dir,
        groups=transfer_init.resolve_groups(arm="r_sd500_deltanet"),
        seed=0,
        config=cfg,
        dtype=torch.float32,
        arm="r_sd500_deltanet",
    )
    s2_cfg = dict(s1_cfg, stage="c4")
    s2_out = tmp_path / "runs" / "olmicro" / "r_sd500_deltanet" / "s0"
    s2_sum = train_ppt.train(
        s2_cfg, data_dir=c4_data, out_dir=s2_out, init_from=xfer_dir, tokenizer=tok, device_override="cpu"
    )
    assert s2_sum["saved_steps"] == [0, 3]
    tl = loss_gap.trainer_loss(s2_out)
    assert set(tl.keys()) == {1, 2, 3}

    streams = formal_streams(tok, n=2, length=24, seed=9, bos=False, k=32)
    fm = formal_metrics(m3, streams, tok, bz=2, bos=False, k=32)
    assert np.isfinite(fm["shuffle"]["loss"]) and 0.0 <= fm["shuffle"]["legal_close"] <= 1.0

    lp, ntok = seq_logprobs(m3, [[1, 2, 3, 4, 5], [1, 2, 3]], bz=2, pad_id=tok.pad_token_id)
    assert lp.shape == (2,) and np.isfinite(lp).all() and (ntok == [4, 2]).all()

    task = DyckTask(tok, variant="shuffle", n=16, t_min=8, t_max=16, seed=0, bos=False, k=32)
    pm = pair_metrics(m3, task, bz=8, pad_id=tok.pad_token_id)
    assert pm["n"] == 16 and 0.0 <= pm["acc"] <= 1.0

    ids_d, D_d, qm_d, causal_d = dyck_inputs(tok, n=2, T=16, nested=False, seed=3, bos=False, k=32)
    masses = descriptor_masses(m3, ids_d, D_d, qm_d, causal_d, bz=2)
    assert masses["unmatched"].shape == (5, 2)
    assert np.isfinite(masses["unmatched"]).all()

    pb = pair_batch(task, torch.device("cpu"), n=4, pad_id=tok.pad_token_id)
    imp = importance(m3, {"dyck_shuffle": pb}, ids_d)
    assert imp["imp_dyck_shuffle"].shape == (5, 2) and np.isfinite(imp["imp_dyck_shuffle"]).all()
    assert imp["imp_c4"].shape == (5, 2) and np.isfinite(imp["imp_c4"]).all()

    w0, w3 = head_weights(m0), head_weights(m3)
    dr_same = drift(w3, w3)
    dr_diff = drift(w0, w3)
    assert dr_same["qk_cos"].shape == (5, 2)
    assert np.allclose(dr_same["qk_cos"], 1.0, atol=1e-5)
    assert np.allclose(dr_same["dq"], 0.0, atol=1e-6)
    assert (dr_diff["dq"] > 0).all()


def test_ppt_knockouts_and_mass_loss_olmicro_7_arms(tmp_path):
    root = tmp_path / "olmicro_ppt"
    arms = ppt_mass_loss.OLMICRO_ARMS
    seeds = ["s0", "s1"]
    steps = [0, 250, 500, 1000]
    layer_types = ["linear_attention"] * 4 + ["full_attention"] + ["linear_attention"] * 4 + ["full_attention"]
    rng = np.random.default_rng(42)

    for arm in arms:
        for s in seeds:
            scan_dir = root / "concept_scan" / "olmicro" / arm / s
            scan_dir.mkdir(parents=True, exist_ok=True)
            for idx, st in enumerate(steps):
                base_val = 0.1 + 0.15 * idx + (0.05 if arm == "r_sd500_deltanet" else 0.0)
                mass = (rng.uniform(0.0, 0.2, size=(10, 8))).tolist()
                mass[4][2] = min(0.95, base_val)
                mass[3][1] = min(0.90, base_val * 0.8)
                scan_doc = {
                    "n_layers": 10,
                    "n_heads": 8,
                    "layer_types": layer_types,
                    "subsets": {
                        t: {"concepts": {"attend_clause_subject": {"mass": mass}}}
                        for t in ppt_mass_loss.TEMPLATES
                    },
                }
                (scan_dir / f"step{st}.json").write_text(json.dumps(scan_doc))

            run_dir = root / "runs" / "olmicro" / arm / s
            run_dir.mkdir(parents=True, exist_ok=True)
            with open(run_dir / "evals.jsonl", "w") as fh:
                for idx, st in enumerate(steps):
                    loss = 6.0 - 0.7 * idx - (0.1 if arm == "r_sd500_deltanet" else 0.0)
                    fh.write(json.dumps({"step": st, "c4_loss": loss}) + "\n")
            hist = [{"step": k * 5, "loss": 6.0 - 0.01 * k} for k in range(1, 21)]
            (run_dir / "trainer_state.json").write_text(json.dumps({"log_history": hist}))

            sem_dir = root / f"decomp_olmicro_{s}" / arm / "sva_all" / "step1000" / "c1e-3" / "semantics"
            sem_dir.mkdir(parents=True, exist_ok=True)
            (sem_dir / "circuit.json").write_text(
                json.dumps(
                    {
                        "subject": ["L4H2"],
                        "salience": ["L3H1"],
                        "graph_mass": {"L4H2": {"clause_subj": 0.72}, "L3H1": {"clause_subj": 0.12}},
                    }
                )
            )
            (sem_dir / "consistency_circuit.json").write_text(
                json.dumps(
                    {
                        "results": {
                            "full": {
                                "sva_nounpp": {
                                    "knockout": {
                                        "L3H1": {"pair_match": 0.85},
                                        "L4H2": {"pair_match": 0.65},
                                        "all": {"pair_match": 0.55},
                                    }
                                },
                                "sva_rc": {
                                    "knockout": {
                                        "L3H1": {"pair_match": 0.90},
                                        "L4H2": {"pair_match": 0.70},
                                        "all": {"pair_match": 0.60},
                                    }
                                },
                            }
                        }
                    }
                )
            )

    ko = ppt_knockouts.compute_knockouts(
        str(root), recipe="olmicro", step=1000, arms=arms, seeds=seeds, auto_heads=True
    )
    assert len(ko) == len(arms) * len(seeds)
    assert ko["r_sd500_deltanet/s0"] == [0.15, 0.35, 0.45]

    ml = ppt_mass_loss.collect_mass_loss(
        str(root), recipe="olmicro", arms=arms, seeds=seeds, steps=steps, auto_subject_head=True
    )
    assert len(ml) == len(arms) * len(seeds)
    rec = ml["r_sd500_deltanet/s0"]
    assert rec["prog_head"] == "L4H2"
    assert len(rec["best"]) == len(steps)
    assert len(rec["best_full_attn"]) == len(steps)
    assert len(rec["best_deltanet"]) == len(steps)
    assert rec["best_full_attn"][-1] > rec["best_deltanet"][-1]

    ml_path = tmp_path / "olmicro_mass_loss.json"
    corr_path = tmp_path / "olmicro_corr.json"
    ml_path.write_text(json.dumps(ml))
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ppt" / "ppt_mass_loss_corr.py"),
            str(ml_path),
            "--metric",
            "best_full_attn",
            "--seeds",
            "s0",
            "s1",
            "--steps",
            "0",
            "250",
            "500",
            "1000",
            "--out",
            str(corr_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    corr = json.loads(corr_path.read_text())
    assert "pooled" in corr and "demeaned" in corr and "paired_250-1000" in corr
