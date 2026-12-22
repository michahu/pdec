import os
import sys

import fire

PPT_REPO = os.environ.get("PPT_REPO", os.path.join(os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"), "pre-pretraining"))
sys.path.insert(0, PPT_REPO)
import train as T

CKPT_STEPS = {
    "formal": [0, 10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1250, 1500,
               1750, 2000, 2500, 3000, 4000],
    "c4": [0, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000,
           4000, 5000, 6000, 8000, 10000],
    "c4_sparse": [0, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000],
}


def make_callback(stage):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    tok.add_special_tokens({"pad_token": "<|padding|>"})

    class DenseSave(T.SaveAtStepsCallback):
        def __init__(self, save_steps, output_dir):
            super().__init__(CKPT_STEPS[stage], output_dir)

        def _save(self, model, step):
            d = f"{self.output_dir}/ckpt/step{step}"
            model.save_pretrained(d)
            tok.save_pretrained(d)
            print(f"Saved model at step {step}", flush=True)

        def on_train_begin(self, args, state, control, **kwargs):
            if 0 in self.save_steps and state.global_step == 0:
                self._save(kwargs["model"], 0)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in self.save_steps:
                self._save(kwargs["model"], state.global_step)

    return DenseSave


RECIPES = {
    "paper": dict(main=dict(bsz=16, gradient_accumulation_steps=2, lr=5e-4, warmup_steps=1000, min_lr_rate=0.1),
                  config=dict(weight_decay=0.1, adam_epsilon=1e-6, max_grad_norm=1.0)),
    "release": dict(main=dict(bsz=32, gradient_accumulation_steps=1, lr=1e-3, warmup_steps=500, min_lr_rate=0.1),
                    config=dict()),
}


def main(stage="c4", recipe="paper", ckpt="dense", **kwargs):
    assert stage in CKPT_STEPS, stage
    import datasets
    datasets.disable_caching()
    r = RECIPES[recipe]
    for k, v in r["main"].items():
        kwargs.setdefault(k, v)
    sft_config = T.SFTConfig

    def SFTConfig(**kw):
        kw.update(r["config"])
        print("SFTConfig overrides:", r["config"], flush=True)
        return sft_config(**kw)

    T.SFTConfig = SFTConfig
    T.SaveAtStepsCallback = make_callback(stage if ckpt == "dense" else f"{stage}_{ckpt}")
    kwargs.setdefault("report_to", "none")
    kwargs["use_callback"] = True
    T.main(**kwargs)


if __name__ == "__main__":
    fire.Fire(main)
