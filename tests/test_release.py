import ast
import json
import sys

import pytest

from pdec.extract import Program
from pdec.graph import head_node, path_node
from pdec.mix.lego_rolemap import graph_heads
from pdec.ppt import evals
from scripts.ppt.circuit_semantics import key_sources
from scripts.ppt.ppt_knockouts import compute_knockouts
from scripts.ppt.ppt_mass_loss import _discover_subject_head


def test_head_sources_use_structured_ir(tmp_path):
    cfg = {
        0: dict(qk=[[("wte", "wte", "pass")]], v=[["wte", "bias"]], mlp=[]),
        1: dict(layer_type="linear_attention", q=[["wte"]], k=[[path_node(0, 0, "wte")]],
                v=[["wte"]], g=[["wte"]], mlp=[]),
        2: dict(qk=[[("wte", head_node(1, 0), "pass")]], v=[["wte"]], mlp=[]),
        "lm_head": [path_node(2, 0, "wte")],
    }
    program = Program(cfg, 1)
    ast.parse(program.render())
    ir = tmp_path / "extract" / "ir.json"
    ir.parent.mkdir()
    ir.write_text(json.dumps({"statements": program.stmts}))
    assert graph_heads(tmp_path) == ["L0H0", "L1H0", "L2H0"]
    assert key_sources(ir) == {"L0H0": set(), "L1H0": {"L0H0"}, "L2H0": {"L1H0"}}


def test_knockout_and_attention_use_the_measured_head(tmp_path):
    sem = tmp_path / "decomp_release_s0/c4_only/sva_all/step1000/c1/semantics"
    sem.mkdir(parents=True)
    ko = {"L11H7": {"pair_match": 0.9}, "L1H1": {"pair_match": 0.6}, "all": {"pair_match": 0.5}}
    full = {t: {"knockout": ko} for t in ("sva_nounpp", "sva_rc")}
    (sem / "consistency_circuit.json").write_text(json.dumps({"results": {"full": full}}))
    assert compute_knockouts(tmp_path, arms=["c4_only"], seeds=["s0"]) == {}
    circuit = {"subject": ["L11H7", "L1H1"],
               "graph_mass": {"L11H7": {"clause_subj": 0.55}, "L1H1": {"clause_subj": 0.9}}}
    (sem / "circuit.json").write_text(json.dumps(circuit))
    assert _discover_subject_head(tmp_path, "release", "c4_only", "s0") == "L1H1"
    assert compute_knockouts(tmp_path, arms=["c4_only"], seeds=["s0"]) == {"c4_only/s0": [None, 0.4, 0.5]}


def test_evaluation_cache_settings(tmp_path, monkeypatch):
    out = tmp_path / "evals.jsonl"
    argv = ["evals", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with monkeypatch.context() as patch:
        def capture(path, config):
            path.write_text(json.dumps({"step": 0, "eval_config": config}))
            return {0}

        patch.setattr(evals, "evaluated_steps", capture)
        evals.main()
    evals.main()
    for option in (["--bos"], ["--n_c4", "1"], ["--tokenizer", "another"], ["--pair_tasks", "sva_rc"]):
        monkeypatch.setattr(sys, "argv", argv + option)
        with pytest.raises(ValueError, match="evaluation settings"):
            evals.main()
    out.write_text('{"step": 0, "bos": false}')
    with pytest.raises(ValueError, match="evaluation settings"):
        evals.main()
