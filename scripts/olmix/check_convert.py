import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pdec.olmo_convert import convert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hf_olmo import OLMoConfig, OLMoForCausalLM
    from transformers import AutoTokenizer, LlamaForCausalLM

    convert(a.src, a.out)
    tok = AutoTokenizer.from_pretrained(a.out)
    print("tokenizer eos/pad/bos:", tok.eos_token_id, tok.pad_token_id, tok.bos_token_id)
    cfg = OLMoConfig.from_pretrained(a.src)
    cfg.flash_attention, cfg.init_device = False, "cpu"
    olmo = OLMoForCausalLM.from_pretrained(a.src, config=cfg, torch_dtype=torch.float32).eval()
    llama = LlamaForCausalLM.from_pretrained(a.out, torch_dtype=torch.float32, attn_implementation="eager").eval()
    text = ["The keys to the cabinet are on the table, and the dog that chased the cats was",
            "\\begin{equation} x^2 + y^2 = z^2 \\end{equation} so we"]
    g = torch.Generator().manual_seed(0)
    batches = [torch.tensor([[tok.eos_token_id] + tok(t)["input_ids"]]) for t in text]
    batches.append(torch.randint(2, 50000, (2, 128), generator=g))
    worst = 0.0
    with torch.no_grad():
        for ids in batches:
            lo = olmo(input_ids=ids).logits[..., :llama.config.vocab_size].float()
            ll = llama(input_ids=ids).logits.float()
            d = (lo - ll).abs().max().item()
            agree = (lo.argmax(-1) == ll.argmax(-1)).float().mean().item()
            worst = max(worst, d)
            print(f"shape {tuple(ids.shape)}: max |dlogit| {d:.2e}, argmax agreement {agree:.4f}, "
                  f"logit scale {lo.abs().max().item():.1f}")
    print("PASS" if worst < 1e-3 else "FAIL", worst)


if __name__ == "__main__":
    main()
