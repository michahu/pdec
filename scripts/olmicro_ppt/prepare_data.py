from __future__ import annotations

import argparse
import glob
import gzip
import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from pdec.ppt.formal import dyck_symbol_ids, k_dyck, rand_seq, shuffle_dyck

DEFAULT_TOKENIZER = "allenai/Olmo-3-1025-7B"
DEFAULT_TOKENIZER_REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"

FORMAL_RECIPES = {
    "release": {
        "shuff_dyck": dict(k=64, p_open=0.51, max_depth=8),
        "dyck": dict(k=30, max_depth=16),
        "rand": dict(n_sym=64),
    },
    "paper": {
        "shuff_dyck": dict(k=64, p_open=0.50, max_depth=16),
        "dyck": dict(k=64, max_depth=16),
        "rand": dict(n_sym=64),
    },
}


def build_formal_dataset(
    *,
    kind: str,
    tokenizer,
    out_dir: str | Path,
    n_seq: int,
    seq_len: int = 2048,
    recipe: str = "release",
    seed: int = 0,
    k: int | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = dict(FORMAL_RECIPES[recipe][kind])
    if k is not None:
        if "k" in st:
            st["k"] = k
        if "n_sym" in st:
            st["n_sym"] = k
    sym_k = st.get("k", st.get("n_sym", 64))
    sym_ids, mode = dyck_symbol_ids(tokenizer, k=sym_k)
    sym_arr = np.asarray(sym_ids, dtype=np.uint32)

    rng = random.Random(seed)
    tokens_path = out / "tokens.bin"
    mm = np.memmap(tokens_path, dtype=np.uint32, mode="w+", shape=(n_seq, seq_len))
    for i in range(n_seq):
        if kind == "shuff_dyck":
            seq = shuffle_dyck(rng, seq_len, k=st["k"], p_open=st["p_open"], max_depth=st["max_depth"])
        elif kind == "dyck":
            seq = k_dyck(rng, seq_len, k=st["k"], max_depth=st["max_depth"])
        elif kind == "rand":
            seq = rand_seq(rng, seq_len, n_sym=st["n_sym"])
        else:
            raise ValueError(f"Unknown formal kind {kind!r}")
        mm[i] = sym_arr[np.asarray(seq, dtype=np.int64)]
    mm.flush()
    del mm

    meta = {
        "kind": kind,
        "recipe": recipe,
        "settings": st,
        "encoding_mode": mode,
        "n_seq": n_seq,
        "seq_len": seq_len,
        "total_tokens": n_seq * seq_len,
        "dtype": "uint32",
        "seed": seed,
        "bos": False,
        "symbol_ids_sample": [int(x) for x in sym_ids[:8]],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {tokens_path}: shape=({n_seq}, {seq_len}), mode={mode}, settings={st}", flush=True)
    return meta


def build_c4_dataset(
    *,
    files: list[str | Path],
    tokenizer,
    out_dir: str | Path,
    n_seq: int,
    seq_len: int = 2048,
    bos: bool = False,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not files:
        raise ValueError("No C4 input files provided")

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    if eos_id is None:
        eos_id = 0
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = eos_id

    tokens_path = out / "tokens.bin"
    mm = np.memmap(tokens_path, dtype=np.uint32, mode="w+", shape=(n_seq, seq_len))
    buf: list[int] = []
    written = 0
    n_docs = 0

    def open_shard(p: Path):
        return gzip.open(p, "rt", encoding="utf-8") if str(p).endswith(".gz") else open(p, "rt", encoding="utf-8")

    for fpath in files:
        if written >= n_seq:
            break
        p = Path(fpath)
        with open_shard(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                text = json.loads(line)["text"]
                try:
                    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                except TypeError:
                    ids = tokenizer(text)["input_ids"]
                if not ids:
                    continue
                n_docs += 1
                if bos:
                    buf.append(int(bos_id))
                buf.extend(int(x) for x in ids)
                buf.append(int(eos_id))
                while len(buf) >= seq_len and written < n_seq:
                    mm[written] = np.asarray(buf[:seq_len], dtype=np.uint32)
                    del buf[:seq_len]
                    written += 1
                if written >= n_seq:
                    break
    mm.flush()
    del mm

    if written < n_seq:
        raw = np.memmap(tokens_path, dtype=np.uint32, mode="r", shape=(n_seq, seq_len))
        trimmed = np.array(raw[:written], dtype=np.uint32)
        del raw
        trimmed.tofile(tokens_path)
        n_seq = written

    meta = {
        "kind": "c4",
        "files": [str(f) for f in files],
        "n_docs": n_docs,
        "n_seq": n_seq,
        "seq_len": seq_len,
        "total_tokens": n_seq * seq_len,
        "dtype": "uint32",
        "bos": bos,
        "eos_token_id": int(eos_id),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {tokens_path}: shape=({n_seq}, {seq_len}), docs={n_docs}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["shuff_dyck", "dyck", "rand", "c4"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=20000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--recipe", choices=["release", "paper"], default="release")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=None, help="optional override for bracket alphabet k")
    ap.add_argument("--c4-glob", default=None, help="glob pattern for C4 JSONL(.gz) shards")
    ap.add_argument("--c4-files", nargs="*", default=None, help="explicit list of C4 JSONL(.gz) files")
    ap.add_argument("--bos", action="store_true", help="prepend BOS before each C4 document (default: False)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--tokenizer-revision", default=DEFAULT_TOKENIZER_REVISION)
    args = ap.parse_args()

    tok_kw = {}
    if args.tokenizer_revision and not Path(args.tokenizer).exists():
        tok_kw["revision"] = args.tokenizer_revision
    tok = AutoTokenizer.from_pretrained(args.tokenizer, **tok_kw)

    if args.kind == "c4":
        files = list(args.c4_files or [])
        if args.c4_glob:
            files.extend(sorted(glob.glob(args.c4_glob)))
        if not files:
            ap.error("--kind c4 requires --c4-glob or --c4-files")
        build_c4_dataset(
            files=files, tokenizer=tok, out_dir=args.out, n_seq=args.n_seq, seq_len=args.seq_len, bos=args.bos
        )
    else:
        build_formal_dataset(
            kind=args.kind,
            tokenizer=tok,
            out_dir=args.out,
            n_seq=args.n_seq,
            seq_len=args.seq_len,
            recipe=args.recipe,
            seed=args.seed,
            k=args.k,
        )


if __name__ == "__main__":
    main()
