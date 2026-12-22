def parse_clauses(tokens):
    q = tokens.index("Output:")
    return {tokens[s]: (tokens[s + 2], tokens[s + 3]) for s in range(2, q, 5)}


def root_constant(clauses):
    return 0 if any(arg == "0" for _, arg in clauses.values()) else 1


def parent_lookup(clauses, letter):
    return clauses[letter]


def nots_on_path(clauses, letter):
    n = 0
    for _ in range(len(clauses)):
        mod, arg = parent_lookup(clauses, letter)
        n += mod == "not"
        if arg in ("0", "1"):
            return n
        letter = arg
    return None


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
    k = nots_on_path(clauses, query)
    if k is None:
        return out
    out[answer_row] = str((root_constant(clauses) + k) % 2)
    return out
