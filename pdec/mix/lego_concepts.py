from __future__ import annotations

import numpy as np

ROLES = {"lhs": 0, "eq": 1, "mod": 2, "arg": 3, "sep": 4}


def _tokens(ctx):
    return [t.strip() for t in ctx.tokens]


def parse(ctx):
    if getattr(ctx, "_lego", None) is not None:
        return ctx._lego
    tok = _tokens(ctx)
    m = 0
    while 2 + 5 * m + 4 < len(tok) and tok[2 + 5 * m + 1] == "=" and tok[2 + 5 * m] != "Output:":
        m += 1
    lhs = [tok[2 + 5 * s] for s in range(m)]
    arg = [tok[2 + 5 * s + 3] for s in range(m)]
    mod = [tok[2 + 5 * s + 2] for s in range(m)]
    def_slot = {v: s for s, v in enumerate(lhs)}
    parent = [def_slot.get(a) for a in arg]
    child = [None] * m
    for s, p in enumerate(parent):
        if p is not None:
            child[p] = s
    depth = []
    for s in range(m):
        d, x = 0, s
        while parent[x] is not None:
            x, d = parent[x], d + 1
        depth.append(d)
    q_pos = 3 + 5 * m
    q = tok[q_pos] if q_pos < len(tok) else None
    hops = []
    x = def_slot.get(q)
    while x is not None:
        hops.append(x)
        x = parent[x]
    role = np.array(["other"] * len(tok), dtype=object)
    slot = np.full(len(tok), -1)
    for s in range(m):
        for r, name in enumerate(ROLES):
            role[2 + 5 * s + r] = name
            slot[2 + 5 * s + r] = s
    for off, name in enumerate(["out", "qvar", "qeq", "qval", "ans"]):
        if 2 + 5 * m + off < len(tok):
            role[2 + 5 * m + off] = name
    ctx._lego = dict(m=m, lhs=lhs, arg=arg, mod=mod, def_slot=def_slot, parent=parent, child=child, depth=depth,
                     q=q, hops=hops, role=role, slot=slot, tokens=tok)
    return ctx._lego


def _pos(s, role):
    return 2 + 5 * s + ROLES[role]


def _keys(s, role):
    return [2 + 5 * s + r for r in range(5)] if role == "clause" else [_pos(s, role)]


def _mark(S, i, keys):
    for k in keys:
        if k <= i:
            S[i, k] = 1


def _finish(ctx, S):
    S = S.copy()
    empty = ~(S > 0).any(1)
    S[empty, 0] = 1.0
    return np.where(ctx.causal, S, 0.0)


def own(role):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        for i in range(ctx.T):
            if P["slot"][i] >= 0:
                _mark(S, i, _keys(P["slot"][i], role))
        return _finish(ctx, S)
    fn.__name__ = f"own_{role}"
    return fn


def _related(rel, role):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        for i in range(ctx.T):
            s = P["slot"][i]
            if s >= 0 and P[rel][s] is not None:
                _mark(S, i, _keys(P[rel][s], role))
        return _finish(ctx, S)
    fn.__name__ = f"{rel}_{role}"
    return fn


def parent(role="sep"):
    return _related("parent", role)


def child(role="sep"):
    return _related("child", role)


def definition(ctx):
    P = parse(ctx)
    S = np.zeros((ctx.T, ctx.T))
    for i, t in enumerate(P["tokens"]):
        s = P["def_slot"].get(t)
        if s is not None and _pos(s, "lhs") <= i:
            S[i, _pos(s, "lhs")] = 1
    return _finish(ctx, S)


QUERY_ROLES = ("qvar", "qeq", "qval")


def hop(h, role="sep"):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        if h < len(P["hops"]):
            for i in range(ctx.T):
                if P["role"][i] in QUERY_ROLES:
                    _mark(S, i, _keys(P["hops"][h], role))
        return _finish(ctx, S)
    fn.__name__ = f"hop{h}_{role}"
    return fn


def root(role="sep"):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        if P["hops"]:
            for i in range(ctx.T):
                if P["role"][i] in QUERY_ROLES:
                    _mark(S, i, _keys(P["hops"][-1], role))
        return _finish(ctx, S)
    fn.__name__ = f"root_{role}"
    return fn


def down(h, role="sep"):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        x = P["hops"][0] if P["hops"] else None
        for _ in range(h):
            x = P["child"][x] if x is not None else None
        if x is not None:
            for i in range(ctx.T):
                if P["role"][i] in QUERY_ROLES:
                    _mark(S, i, _keys(x, role))
        return _finish(ctx, S)
    fn.__name__ = f"down{h}_{role}"
    return fn


def _token_set(name, toks):
    def fn(ctx):
        P = parse(ctx)
        hit = np.array([t in toks for t in P["tokens"]]) & (P["slot"] >= 0)
        S = np.where(ctx.causal & hit[None, :], 1.0, 0.0)
        return _finish(ctx, S)
    fn.__name__ = name
    return fn


constants = _token_set("constants", ("0", "1"))
nots = _token_set("nots", ("not",))
mods = _token_set("mods", ("not", "val"))


def definer(role="clause"):
    def fn(ctx):
        P = parse(ctx)
        S = np.zeros((ctx.T, ctx.T))
        for i in range(ctx.T):
            s = P["slot"][i]
            if s >= 0 and P["parent"][s] is not None:
                _mark(S, i, _keys(P["parent"][s], role))
            elif P["role"][i] in QUERY_ROLES and P["hops"]:
                _mark(S, i, _keys(P["hops"][0], role))
        return _finish(ctx, S)
    fn.__name__ = f"definer_{role}"
    return fn


def own_lhs_or_query(ctx):
    P = parse(ctx)
    S = np.zeros((ctx.T, ctx.T))
    qvar = 3 + 5 * P["m"]
    for i in range(ctx.T):
        if P["slot"][i] >= 0:
            _mark(S, i, _keys(P["slot"][i], "lhs"))
        elif P["role"][i] in QUERY_ROLES:
            _mark(S, i, [qvar])
    return _finish(ctx, S)


def prev(k=1):
    def fn(ctx):
        return _finish(ctx, (ctx.offset == k).astype(float))
    fn.__name__ = f"prev{k}"
    return fn


def self_pos(ctx):
    return _finish(ctx, (ctx.offset == 0).astype(float))


def out_token(ctx):
    P = parse(ctx)
    S = np.zeros((ctx.T, ctx.T))
    _ = [_mark(S, i, [2 + 5 * P["m"]]) for i in range(ctx.T)]
    return _finish(ctx, S)


def args(ctx):
    P = parse(ctx)
    hit = np.array([r == "arg" for r in P["role"]])
    return _finish(ctx, np.where(ctx.causal & hit[None, :], 1.0, 0.0))


def weighted(pairs):
    def fn(ctx):
        return sum(w * (f(ctx) > 0) for f, w in pairs)
    fn.__name__ = "+".join(f"{w:.1f}*{getattr(f, '__name__', 'fn')}" for f, w in pairs)
    return fn


def token_logits(table):
    def fn(ctx):
        tok = np.array(_tokens(ctx), dtype=object)
        w = np.array([table.get(t, 0.0) for t in tok], dtype=float)
        return np.where(ctx.causal, w[None, :], 0.0)
    fn.__name__ = "tokens(" + ",".join(f"{t}:{w}" for t, w in table.items()) + ")"
    return fn


def with_role(sel, role, new):
    def fn(ctx):
        S = np.array(sel(ctx), dtype=float)
        rows = parse(ctx)["role"] == role
        S[rows] = new(ctx)[rows]
        return S
    fn.__name__ = f"{getattr(sel, '__name__', 'sel')}|{role}:{getattr(new, '__name__', 'fn')}"
    return fn


def by_depth(table):
    def fn(ctx):
        d = len(parse(ctx)["hops"]) - 1
        return table[d](ctx) if d in table else np.full((ctx.T, ctx.T), np.nan)
    fn.__name__ = "by_depth(" + ",".join(f"{d}:{getattr(f, '__name__', 'fn')}" for d, f in table.items()) + ")"
    return fn


def by_role(table, rest="unspecified"):
    def fn(ctx):
        P = parse(ctx)
        S = bos(ctx) if rest == "bos" else np.full((ctx.T, ctx.T), np.nan)
        for role, f in table.items():
            rows = P["role"] == role
            if rows.any():
                S[rows] = f(ctx)[rows]
        return S
    fn.__name__ = "by_role(" + ",".join(f"{r}:{getattr(f, '__name__', 'fn')}" for r, f in table.items()) + ")"
    return fn


def same_token(ctx):
    S = ((ctx.ids[:, None] == ctx.ids[None, :]) & (ctx.j < ctx.i)).astype(float)
    return _finish(ctx, S)


def bos(ctx):
    S = np.zeros((ctx.T, ctx.T))
    S[:, 0] = 1
    return np.where(ctx.causal, S, 0.0)


QUERY_BLOCK = ("out", "qvar", "qeq", "qval", "ans")
LETTER_SET = set("abcdefghijklmnopqrstuvwxyz")


def facts(ctx):
    if getattr(ctx, "_lego_facts", None) is not None:
        return ctx._lego_facts
    P = parse(ctx)
    m, val = P["m"], [None] * P["m"]
    for s in sorted(range(m), key=lambda s: P["depth"][s]):
        own = 1 if P["mod"][s] == "not" else 0
        val[s] = (int(P["arg"][s]) if P["parent"][s] is None else val[P["parent"][s]]) ^ own
    hops = P["hops"]
    qd = len(hops) - 1

    def nots_up(x):
        n = 0
        while x is not None:
            n, x = n + (P["mod"][x] == "not"), P["parent"][x]
        return n
    q = {}
    if hops:
        q = dict(qdepth=qd, answer=val[hops[0]], root_const=int(P["arg"][hops[-1]]),
                 path_parity=sum(P["mod"][x] == "not" for x in hops) % 2, path_nots=nots_up(hops[0]),
                 parity_above=nots_up(P["parent"][hops[0]]) % 2,
                 parent_value=val[P["parent"][hops[0]]] if P["parent"][hops[0]] is not None else None,
                 all_parity=sum(md == "not" for md in P["mod"]) % 2, qmod=P["mod"][hops[0]],
                 qslot=int(hops[0]), root_slot=int(hops[-1]))
    out = []
    tok = P["tokens"]
    for i in range(ctx.T):
        r, s = P["role"][i], P["slot"][i]
        f = {"role": r, "pos": i, "token": tok[i], "letter": tok[i] if tok[i] in LETTER_SET else None}
        if s >= 0:
            par, ch = P["parent"][s], P["child"][s]
            f.update(slot=int(s), depth=P["depth"][s], mod=P["mod"][s], value=val[s], on_path=s in hops,
                     root=par is None, parent_before=bool(par is None or par < s),
                     child_before=bool(ch is not None and ch < s), nots_up=nots_up(s), parity_up=nots_up(s) % 2,
                     qdepth=qd)
        elif r in QUERY_BLOCK:
            f.update(q)
        out.append(f)
    ctx._lego_facts = out
    return out


def position(role=None, **conds):
    def fn(ctx):
        F = facts(ctx)
        ok = np.zeros(ctx.T)
        for i, f in enumerate(F):
            if role == "clause" and f["role"] not in ROLES or role == "query" and f["role"] not in QUERY_BLOCK:
                continue
            if role not in (None, "clause", "query") and f["role"] != role:
                continue
            if all(f.get(k) == v for k, v in conds.items()):
                ok[i] = 1.0
        return ok
    fn.__name__ = "position(" + ",".join([f"{role}"] * (role is not None) + [f"{k}={v}" for k, v in conds.items()]) + ")"
    return fn


def resolve(tokens):
    tok = [t.strip() for t in tokens]
    m = 0
    while tok[2 + 5 * m] != "Output:":
        m += 1
    defs = {tok[2 + 5 * s]: (tok[2 + 5 * s + 2], tok[2 + 5 * s + 3]) for s in range(m)}
    v, flips = tok[3 + 5 * m], 0
    while defs[v][1] not in ("0", "1"):
        flips += defs[v][0] == "not"
        v = defs[v][1]
    flips += defs[v][0] == "not"
    return str((int(defs[v][1]) + flips) % 2)
