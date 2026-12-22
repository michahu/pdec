def parse_clauses(tokens):
    q = tokens.index("Output:")
    return {tokens[s]: (tokens[s + 2], tokens[s + 3]) for s in range(2, q, 5)}


def predict(tokens):
    tokens = [t.strip() for t in tokens]
    out = [None] * len(tokens)
    if "Output:" not in tokens:
        return out
    q = tokens.index("Output:")
    answer_row = q + 3
    if answer_row >= len(tokens):
        return out
    clauses = parse_clauses(tokens)
    query = tokens[q + 1]
    if query not in clauses:
        return out
    root = 0 if any(a == "0" for _, a in clauses.values()) else 1
    mod, parent = clauses[query]
    if parent in ("0", "1"):
        ans = int(parent)
    elif parent in clauses and clauses[parent][1] in ("0", "1"):
        ans = root ^ (mod == "not")
    elif all(a != query for _, a in clauses.values()):
        ans = (root + sum(m == "not" for m, _ in clauses.values())) % 2
    else:
        return out
    out[answer_row] = str(ans)
    return out
