import argparse
import os
import sys

OLMIX_REPO = os.environ.get("OLMIX_REPO", "./continual-mixing")

DENSE_STEPS = sorted({0, 64, 128, 256, 512} | set(range(1000, 10001, 1000)) | set(range(12500, 50001, 2500)))
DATA_EOS, DATA_PAD = 50279, 1
TOKENIZER = "allenai/gpt-neox-olmo-dolma-v1_5"


def _pythia_classes(name):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    class Config:
        @staticmethod
        def from_pretrained(_model_dir):
            c = GPTNeoXConfig.from_pretrained(name)
            c.bos_token_id = c.eos_token_id = DATA_EOS
            c.pad_token_id = DATA_PAD
            return c

    class Model:
        def __new__(cls, config, init_params=True):
            return GPTNeoXForCausalLM(config)

        @staticmethod
        def from_pretrained(model_dir):
            return GPTNeoXForCausalLM.from_pretrained(model_dir)

    return Config, Model


def _olmo_cpu_classes(cfg_cls, model_cls):
    def fix(c):
        c.flash_attention, c.init_device = False, "cpu"
        return c

    class Config:
        @staticmethod
        def from_pretrained(d):
            return fix(cfg_cls.from_pretrained(d))

    class Model:
        def __new__(cls, config, init_params=True):
            return model_cls(fix(config), init_params=init_params)

        @staticmethod
        def from_pretrained(d):
            return model_cls.from_pretrained(d, config=fix(cfg_cls.from_pretrained(d)))

    return Config, Model


def _dense_trainer(base, offset):
    from transformers import TrainerCallback

    class DenseSave(TrainerCallback):
        def __init__(self, trainer):
            self.trainer, self.tok = trainer, None

        def _save(self, local_step):
            g = offset + local_step
            if g not in DENSE_STEPS or not self.trainer.is_world_process_zero():
                return
            out = os.path.join(self.trainer.args.output_dir, "ckpts", f"step{g}")
            if not os.path.exists(os.path.join(out, "config.json")):
                self.trainer.model.save_pretrained(out, safe_serialization=True)
                if self.tok is None:
                    from transformers import AutoTokenizer
                    self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
                self.tok.save_pretrained(out)

        def on_train_begin(self, args, state, control, **kw):
            self._save(state.global_step)

        def on_step_end(self, args, state, control, **kw):
            self._save(state.global_step)

    class DenseTrainer(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.add_callback(DenseSave(self))

    return DenseTrainer


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--arch", default="olmo", choices=["olmo", "pythia-160m"])
    pre.add_argument("--step_offset", type=int, default=0)
    known, rest = pre.parse_known_args()
    train_py = os.path.join(OLMIX_REPO, "train.py")
    if not os.path.isfile(train_py):
        if any(h in rest for h in ("-h", "--help")):
            pre.print_help()
            return
        raise SystemExit(
            f"OLMIX_REPO={OLMIX_REPO!r} does not contain train.py; set OLMIX_REPO=/path/to/continual-mixing."
        )
    sys.path.insert(0, OLMIX_REPO)
    sys.argv = [train_py] + rest
    import train as T

    if known.arch != "olmo":
        T.OLMoConfig, T.OLMoForCausalLM = _pythia_classes(f"EleutherAI/{known.arch}")
    elif not T.torch.cuda.is_available():
        T.OLMoConfig, T.OLMoForCausalLM = _olmo_cpu_classes(T.OLMoConfig, T.OLMoForCausalLM)
    T.Trainer = _dense_trainer(T.Trainer, known.step_offset)
    T.main()


if __name__ == "__main__":
    main()
