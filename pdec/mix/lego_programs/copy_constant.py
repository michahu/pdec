def predict(tokens):
    tokens = [t.strip() for t in tokens]
    q = tokens.index("Output:")
    ans = next(t for t in tokens[:q] if t in ("0", "1"))
    return [ans if i == q + 3 else None for i in range(len(tokens))]
