import fire
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

GROUPS = {
    "embed": lambda n: n.startswith("gpt_neox.embed_in."),
    "unembed": lambda n: n.startswith("embed_out."),
    "attn": lambda n: ".attention." in n,
    "mlp": lambda n: ".mlp." in n,
    "ln": lambda n: "layernorm" in n or "final_layer_norm" in n,
}


def main(src, out, groups="attn,mlp,ln", seed=3407, compare=None, model_name="EleutherAI/pythia-160m"):
    if isinstance(groups, (tuple, list)):
        groups = list(groups)
    groups = list(GROUPS) if groups == "all" else [g for g in (groups if isinstance(groups, list) else str(groups).split(",")) if g]
    set_seed(seed)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name), torch_dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2")
    sd = model.state_dict()
    if compare:
        ref = AutoModelForCausalLM.from_pretrained(compare, torch_dtype=torch.bfloat16).state_dict()
        diff = max((sd[k].float() - ref[k].float()).abs().max().item() for k in sd if k in ref)
        print(f"base init vs {compare}: max |diff| = {diff:.3g}", flush=True)
        assert diff == 0, "base init differs from the C4-only init"
    counts = {g: 0 for g in groups}
    if src != "none":
        s = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16).state_dict()
        for k in sd:
            hit = [g for g in groups if GROUPS[g](k)]
            assert len(hit) <= 1, (k, hit)
            if hit:
                sd[k].copy_(s[k])
                counts[hit[0]] += s[k].numel()
        print("tensors in no group (kept from the base init):",
              [k for k in sd if not any(f(k) for f in GROUPS.values())])
    model.load_state_dict(sd)
    print("transferred parameters per group:", counts, flush=True)
    model.save_pretrained(out)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(out)
    open(f"{out}/transfer.json", "w").write(__import__("json").dumps(dict(src=src, groups=groups, seed=seed,
                                                                             counts=counts)))


if __name__ == "__main__":
    fire.Fire(main)
