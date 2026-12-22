import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "allenai/DataDecide-data-recipes"
SHARDS = {
    "arxiv": ("redpajama_v1_decon_fix/arxiv/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy",
              "redpajama_v1_decon_fix/arxiv/gpt-neox-olmo-dolma-v1_5/part-30-00000.npy"),
    "open_web_math": ("proof-pile-2/v0_decontaminated/open-web-math/train/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy",
                      "proof-pile-2/v0_decontaminated/open-web-math/train/gpt-neox-olmo-dolma-v1_5/part-09-00000.npy"),
    "reddit": ("reddit/v5-dedupe-pii-nsfw-toxic-fuzzydd-length/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy",
               "reddit/v5-dedupe-pii-nsfw-toxic-fuzzydd-length/gpt-neox-olmo-dolma-v1_5/part-48-00000.npy"),
    "stackexchange": ("redpajama_v1_decon_fix/stackexchange/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy",
                      "redpajama_v1_decon_fix/stackexchange/gpt-neox-olmo-dolma-v1_5/part-24-00000.npy"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("PDEC_OLMIX_DATA", "./data/datadecide"))
    ap.add_argument("--mix_dir", default="configs/olmix/data-mixes")
    ap.add_argument("--c4_source", default=None,
                    help="optional dir containing c4_{train,eval}.txt to copy (configs/olmix/data-mixes already includes them)")
    ap.add_argument("--fetch_c4", action="store_true",
                    help="also download all C4 shards listed in <mix_dir>/c4_{train,eval}.txt")
    a = ap.parse_args()
    root = Path(a.data_root)
    hf_dir = root / "datadecide_hf"
    hf_dir.mkdir(parents=True, exist_ok=True)
    link = root / "datadecide"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(Path("datadecide_hf") / "preprocessed", target_is_directory=True)
    mix = Path(a.mix_dir)
    mix.mkdir(parents=True, exist_ok=True)
    for dom, (train, ev) in SHARDS.items():
        for rel in (train, ev):
            p = hf_hub_download(REPO, f"preprocessed/{rel}", repo_type="dataset", local_dir=str(hf_dir))
            print(dom, os.path.getsize(p), p, flush=True)
        (mix / f"{dom}_train.txt").write_text(f"datadecide/{train}\n")
        (mix / f"{dom}_eval.txt").write_text(f"datadecide/{ev}\n")
    if a.c4_source:
        for split in ("train", "eval"):
            (mix / f"c4_{split}.txt").write_text(Path(a.c4_source, f"c4_{split}.txt").read_text())
    if a.fetch_c4:
        for split in ("train", "eval"):
            f = mix / f"c4_{split}.txt"
            if f.exists():
                for rel in f.read_text().splitlines():
                    rel = rel.strip()
                    if rel:
                        p = hf_hub_download(REPO, rel, repo_type="dataset", local_dir=str(root))
                        print("c4", os.path.getsize(p), p, flush=True)


if __name__ == "__main__":
    main()
