def predict(tokens):
    tokens = [t.strip() for t in tokens]
    q = tokens.index("Output:")
    const = next(t for t in tokens[:q] if t in ("0", "1"))
    ans = str((int(const) + tokens[:q].count("not")) % 2)
    return [ans if i == q + 3 else None for i in range(len(tokens))]
