def predict(tokens):
    tokens = [t.strip() for t in tokens]
    q = tokens.index("Output:")
    clauses = [tokens[i:i + 4] for i in range(2, q, 5)]
    defs = {lhs: (mod, arg) for lhs, _, mod, arg in clauses}
    v, flips = tokens[q + 1], 0
    while True:
        mod, arg = defs[v]
        flips += mod == "not"
        if arg in ("0", "1"):
            break
        v = arg
    ans = str((int(arg) + flips) % 2)
    return [ans if i == q + 3 else None for i in range(len(tokens))]
