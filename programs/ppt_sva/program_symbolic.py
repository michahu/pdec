import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("sva_program", Path(__file__).with_name("program.py"))
_P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_P)
_zero = {k: 0.0 for k in _P.SIGNALS + ("bias",)}
_P.WEIGHTS = {"noun_here": {**_zero, "latest": 1.0}, "verb_here": {**_zero, "main": 1.0}, "pair_bias": {}}


def choose(tokens, candidates):
    return _P.choose(tokens, candidates)
