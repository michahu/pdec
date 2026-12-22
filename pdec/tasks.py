from __future__ import annotations

import inspect
import json
import os
import random
import re
from pathlib import Path

import torch


class Task:
    name = "base"
    seq_level = False
    objective = "kl"

    def batch(self, bz, device):
        raise NotImplementedError

    def describe(self) -> str:
        return self.name

    def _pad(self, seqs, labels, pad_id, device, alts=None):
        T = max(map(len, seqs))
        ids = torch.tensor([s + [pad_id] * (T - len(s)) for s in seqs], device=device)
        lab = torch.tensor([l + [-100] * (T - len(l)) for l in labels], device=device)
        valid = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=device).bool()
        alt = None if alts is None else torch.tensor([a + [-100] * (T - len(a)) for a in alts], device=device)
        return ids, lab, valid, alt


def _word_tokens(tokenizer, num_words):
    frozen = Path(__file__).parent / "data" / "induction_words.json"
    if frozen.exists():
        data = json.loads(frozen.read_text())
        if data["tokens"] == tokenizer.convert_ids_to_tokens(data["token_ids"]):
            return data["token_ids"][:num_words]
    words_file = Path("/usr/share/dict/words")
    words = set(w for w in words_file.read_text().split() if w.islower()) if words_file.exists() else None
    cands = [i for t, i in tokenizer.get_vocab().items()
             if re.fullmatch(r"Ġ[a-z]{4,9}", t) and (words is None or t[1:] in words)]
    return sorted(cands)[:num_words]


class InductionTask(Task):
    name = "induction"
    seq_level = True

    def __init__(self, tokenizer, n_min=8, n_max=12, skip=3, num_words=1000, seed=0, bos=True):
        self.cands = _word_tokens(tokenizer, num_words)
        self.bos = tokenizer.eos_token_id
        self.prefix = [self.bos] if bos else []
        self.n_range, self.skip = (n_min, n_max), skip
        self.rng = random.Random(seed)

    def batch(self, bz, device):
        seqs, labels = [], []
        for _ in range(bz):
            n = self.rng.randint(*self.n_range)
            x = self.rng.sample(self.cands, n)
            ids = self.prefix + x + x
            lab = [-100] * len(ids)
            o = len(self.prefix)
            for i in range(1 + self.skip, n):
                lab[n + o + i] = ids[n + o + i]
            seqs.append(ids)
            labels.append(lab)
        return self._pad(seqs, labels, self.bos, device)


class CorpusTask(Task):
    name = "corpus"

    def __init__(self, tokenizer, dataset="NeelNanda/pile-10k", split="train", seq_len=64, max_docs=2000,
                 heldout=False, seed=0, bos=True):
        from datasets import load_dataset
        ds = load_dataset(dataset, split=split)
        docs = [d["text"] for i, d in enumerate(ds) if i < max_docs and (i % 10 == 0) == heldout]
        self.tokens = []
        for text in docs:
            self.tokens.extend(tokenizer(text)["input_ids"] + [tokenizer.eos_token_id])
        self.bos = tokenizer.eos_token_id
        self.prefix = [self.bos] if bos else []
        self.seq_len = seq_len
        self.rng = random.Random(seed)

    def batch(self, bz, device):
        seqs, labels = [], []
        for _ in range(bz):
            start = self.rng.randrange(0, len(self.tokens) - self.seq_len)
            ids = self.prefix + self.tokens[start:start + self.seq_len - len(self.prefix)]
            seqs.append(ids)
            labels.append([-100] + ids[1:])
        return self._pad(seqs, labels, self.bos, device)


def _encode_no_special(tokenizer, text):
    try:
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    except TypeError:
        return tokenizer(text)["input_ids"]


def data_dir():
    return Path(os.environ.get("PDEC_DATA", Path(__file__).resolve().parent.parent / "data"))


class MinimalPairTask(Task):
    objective = "pair_kl"

    def __init__(self, tokenizer, examples, seed=0, bos=True, n_context=(0, 0)):
        self.bos = tokenizer.eos_token_id
        self.tok, self.use_bos, self.n_context = tokenizer, bos, tuple(n_context)
        self.items, self.sentences, dropped = [], [], 0
        for ex in examples:
            prefix, good, bad = ex[:3]
            self.sentences.append(ex[3] if len(ex) > 3 else prefix + good + ".")
            p = _encode_no_special(tokenizer, prefix)
            g_ids, b_ids = _encode_no_special(tokenizer, good), _encode_no_special(tokenizer, bad)
            if not p or not g_ids or not b_ids or g_ids[0] == b_ids[0]:
                dropped += 1
                continue
            self.items.append((([self.bos] if bos else []) + p, g_ids[0], b_ids[0], prefix))
        if not self.items:
            raise ValueError(f"{self.name}: no usable minimal pairs ({dropped} dropped)")
        self.n_dropped = dropped
        self.cands = sorted({t for ids, g, b, _ in self.items for t in ids[1:] + [g, b]})
        self.rng = random.Random(seed)
        self._order = []

    def _next(self):
        if not self._order:
            self._order = list(range(len(self.items)))
            self.rng.shuffle(self._order)
        return self.items[self._order.pop()]

    def batch(self, bz, device):
        seqs, labels, alts = [], [], []
        for _ in range(bz):
            ids, g, b, prefix = self._next()
            k = self.rng.randint(*self.n_context)
            if k:
                ctx = " ".join(self.rng.choice(self.sentences) for _ in range(k))
                ids = ([self.bos] if self.use_bos else []) + _encode_no_special(self.tok, ctx + " " + prefix)
            seqs.append(ids + [g])
            labels.append([-100] * len(ids) + [g])
            alts.append([-100] * len(ids) + [b])
        return self._pad(seqs, labels, self.bos, device, alts)

    def describe(self):
        ex = self.items[0]
        return (f"{self.name} {len(self.items)} pairs ({self.n_dropped} dropped), "
                f"bos={self.use_bos}, n_context={list(self.n_context)}. Example: {ex[3]!r} -> good {ex[1]} / bad {ex[2]}")


class SVATask(MinimalPairTask):
    SUBSETS = ("simple", "nounpp", "rc", "within_rc")

    def __init__(self, tokenizer, subset="simple", heldout=False, seed=0, bos=True, n_context=(0, 0),
                 rows_per_subset=600):
        assert subset in self.SUBSETS + ("all",), subset
        self.name = f"sva_{subset}"
        rows = []
        for sub in (self.SUBSETS if subset == "all" else (subset,)):
            path = data_dir() / "sva" / f"{sub}_{'test' if heldout else 'train'}.json"
            lines = path.read_text().splitlines()
            if subset == "all":
                random.Random(len(sub)).shuffle(lines)
                lines = lines[:rows_per_subset if not heldout else rows_per_subset // 4]
            rows += lines
        examples = []
        for line in rows:
            r = json.loads(line)
            examples.append((r["clean_prefix"], r["clean_answer"], r["patch_answer"]))
            examples.append((r["patch_prefix"], r["patch_answer"], r["clean_answer"]))
        super().__init__(tokenizer, examples, seed, bos, n_context)


class BlimpTask(MinimalPairTask):

    def __init__(self, tokenizer, paradigm, heldout=False, seed=0, bos=True, n_context=(0, 0)):
        self.name = f"blimp_{paradigm}"
        rows = [json.loads(l) for l in (data_dir() / "blimp" / f"{paradigm}.jsonl").read_text().splitlines() if l]
        if not rows[0]["one_prefix_method"]:
            raise ValueError(f"BLiMP paradigm {paradigm} has no one-prefix formulation")
        self.linguistics_term = rows[0]["linguistics_term"]
        examples = [(r["one_prefix_prefix"], " " + r["one_prefix_word_good"], " " + r["one_prefix_word_bad"],
                     r["sentence_good"]) for i, r in enumerate(rows) if (i % 10 == 0) == heldout]
        super().__init__(tokenizer, examples, seed, bos, n_context)


TASKS = {"induction": InductionTask, "corpus": CorpusTask}


def make_task(name, tokenizer, heldout=False, objective=None, **kwargs):
    if name.startswith("sva_"):
        task = SVATask(tokenizer, subset=name[4:], heldout=heldout, **kwargs)
    elif name.startswith("blimp_"):
        task = BlimpTask(tokenizer, paradigm=name[6:], heldout=heldout, **kwargs)
    elif name.startswith("dyck_"):
        from .ppt.formal import DyckTask
        task = DyckTask(tokenizer, variant=name[5:], heldout=heldout, **kwargs)
    elif name == "synth":
        from .mix.skills import SynthTask
        task = SynthTask(tokenizer, heldout=heldout, **kwargs)
    else:
        cls = TASKS[name]
        if "heldout" in inspect.signature(cls.__init__).parameters:
            kwargs["heldout"] = heldout
        task = cls(tokenizer, **kwargs)
    if objective:
        task.objective = objective
    return task
