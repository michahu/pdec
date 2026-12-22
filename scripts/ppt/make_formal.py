import os
import random
import sys
from multiprocessing import Pool

import fire
import numpy as np

PPT_REPO = os.environ.get("PPT_REPO", os.path.join(os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"), "pre-pretraining"))
sys.path.insert(0, PPT_REPO)
from src import grammar as G

SETTINGS = {
    "paper": dict(shuff_dyck=dict(k=64, p=0.5, max_depth=16), dyck=dict(k=64, max_depth=16), ww=dict(n_sym=128),
                  rand=dict(n_sym=64)),
    "release": dict(shuff_dyck=dict(k=64, p=0.51, max_depth=8), dyck=dict(k=30, max_depth=16), ww=dict(n_sym=64),
                    rand=dict(n_sym=64)),
}


def one(args):
    lang, st, seed, n, L = args
    random.seed(seed)
    np.random.seed(seed)
    out = []
    for _ in range(n):
        if lang == "shuff_dyck":
            seq = G.generate_shuff_dyck(st["k"], L, st["p"], max_depth=st["max_depth"])
        elif lang == "dyck":
            seq = []
            while len(seq) < L:
                s = G.generate_dyck(st["k"], min_depth=1, max_depth=st["max_depth"])
                if s is not None:
                    seq.extend(s)
        elif lang == "rand":
            seq = np.random.randint(0, st["n_sym"], size=L).tolist()
        else:
            seq = G.make_copy_tokens(st["n_sym"], min_w_length=10)
            while len(seq) < L:
                seq.extend(G.make_copy_tokens(st["n_sym"], min_w_length=10))
        out.append(" ".join(map(str, seq[:L])))
    return out


def main(lang="shuff_dyck", n=20000, out=None, recipe="release", length=2048, workers=32, seed=0):
    st = SETTINGS[recipe][lang]
    out = out or os.path.join(os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"), "data", f"{lang}_{recipe}")
    os.makedirs(out, exist_ok=True)
    chunks = [(lang, st, seed * 1000 + i, n // workers + (i < n % workers), length) for i in range(workers)]
    path = os.path.join(out, f"{lang}.txt")
    with Pool(workers) as p, open(path, "w") as f:
        for lines in p.imap(one, chunks):
            f.write("\n".join(lines) + "\n")
    (open(os.path.join(out, "settings.json"), "w")).write(__import__("json").dumps(dict(lang=lang, n=n, **st)))
    print("wrote", path, st)


if __name__ == "__main__":
    fire.Fire(main)
