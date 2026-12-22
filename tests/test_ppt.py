import random
import sys
from pathlib import Path

import numpy as np
import pytest

from pdec.ppt.formal import K, annotate, k_dyck, make_pairs, partners, shuffle_dyck

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".claude" / "skills" / "drasp-concepts"))


def balances(seq):
    c = np.zeros(K, int)
    for s in seq:
        c[s % K] += 1 if s < K else -1
        assert c.min() >= 0, "closed a type that was not open"
    return c


@pytest.mark.parametrize("seed", range(5))
def test_shuffle_dyck_depth_and_validity(seed):
    s = shuffle_dyck(random.Random(seed), 2048)
    depth = np.cumsum([1 if x < K else -1 for x in s])
    assert len(s) == 2048 and depth.min() >= 0 and depth.max() <= 16
    balances(s)


@pytest.mark.parametrize("seed", range(5))
def test_k_dyck_is_well_nested(seed):
    s = k_dyck(random.Random(seed), 600)
    stack = []
    for x in s:
        if x < K:
            stack.append(x)
        else:
            assert stack and stack.pop() == x - K
    p = partners(s, nested=True)
    closes = [i for i, x in enumerate(s) if x >= K]
    assert all(p[i] >= 0 and s[p[i]] == s[i] - K and p[p[i]] == i for i in closes)


def test_unmatched_matches_balances():
    s = shuffle_dyck(random.Random(3), 300)
    a = annotate(s)
    for i in (10, 77, 150, 299):
        types = np.bincount(np.array(s)[a["unmatched"][i]] % K, minlength=K)
        assert (types == balances(s[:i + 1])).all()


def test_stack_top_is_innermost_open():
    s = k_dyck(random.Random(4), 300)
    a = annotate(s, nested=True)
    stack = []
    for i, x in enumerate(s):
        stack.append(i) if x < K else stack.pop()
        assert a["top"][i] == (stack[-1] if stack else -1)


@pytest.mark.parametrize("kind", ["shuffle", "shuffle_seen", "nested", "nested_top"])
def test_pairs_are_legal_and_illegal(kind):
    for prefix, good, bad in make_pairs(kind, 200, seed=1):
        seq = [int(x) for x in prefix.split()]
        g, b = int(good) - K, int(bad) - K
        c = balances(seq)
        if kind.startswith("shuffle"):
            assert c[g] > 0 and c[b] == 0
            if kind == "shuffle_seen":
                assert b in {x % K for x in seq}
        else:
            stack = []
            for x in seq:
                stack.append(x) if x < K else stack.pop()
            assert stack[-1] == g and g != b
            assert (b in stack) == (kind == "nested_top")


def test_concepts_agree_with_annotations():
    import concepts as C

    class Ctx:
        def __init__(self, seq):
            self.tokens = [(" " if i else "") + str(x) for i, x in enumerate(seq)]
            self.T = len(seq)

    s = shuffle_dyck(random.Random(5), 80)
    a = annotate(s)
    assert ((C.unmatched_open(Ctx(s)) > 0) == a["unmatched"]).all()
    P = C.bracket_partner(Ctx(s))
    for q in range(len(s)):
        if s[q] >= K and a["partner"][q] >= 0:
            assert P[q].argmax() == a["partner"][q]
    n = k_dyck(random.Random(6), 80)
    S = C.stack_top(Ctx(n))
    t = annotate(n, nested=True)["top"]
    assert all(S[q].argmax() == t[q] for q in range(len(n)) if t[q] >= 0)
