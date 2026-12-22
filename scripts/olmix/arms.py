import argparse
import os
import re
import subprocess
from pathlib import Path

OUT = os.path.join(os.environ.get("OLMIX_RUNS", "runs_olmix"), "150M")
MIX = "configs/olmix/data-mixes"
DOMAINS = ["arxiv", "c4", "open_web_math", "reddit", "stackexchange"]
SEEDS = [42, 43, 44]
UNIFORM = [0.2] * 5
OLMIX_WEIGHTS = {
    42: [0.23634139079159228, 0.3005765665816413, 0.002227215226253347, 0.21626327427459455, 0.24459155307078237],
    43: [0.21245705064155376, 0.34999414398982864, 0.0035020981734502172, 0.16913197454070245, 0.2649147325720227],
    44: [0.23717948473755254, 0.3018642880637682, 0.004047387352834992, 0.19766385558719532, 0.2592449841685736],
}
OPM_WEIGHTS = {
    42: [0.2035184164199061, 0.22080662520535543, 0.17157781382992876, 0.2125741809555608, 0.19152296354585657],
    43: [0.21346094912089836, 0.21026918522056579, 0.17483900606715758, 0.19706904123500613, 0.2043618183001385],
    44: [0.22196702976280996, 0.20040913979540487, 0.17018970818438256, 0.20436371309789414, 0.20307040912694735],
}


def train_args(model_dir, init, out, steps, warmup, weights, seed):
    return ["--model_dir", model_dir, "--model_init_mode", init, "--output_dir", out, "--max_steps", str(steps),
            "--learning_rate", "5e-4", "--batch_size", "32", "--warmup_steps", str(warmup),
            "--lr_scheduler_type", "wsd",
            "--train_data_file", *[f"{MIX}/{d}_train.txt" for d in DOMAINS],
            "--eval_data_file", *[f"{MIX}/{d}_eval.txt" for d in DOMAINS],
            "--train_weights", *map(str, weights), "--seed", str(seed)]


def jobs(olmo_config, include_opm=False):
    out = []
    for arch in ("olmo", "pythia-160m"):
        a = arch.split("-")[0]
        for s in SEEDS:
            root = f"{OUT}/{a}"
            out.append((f"{a}-natural-s{s}", arch, 0,
                        train_args(olmo_config, "config", f"{root}/natural/s{s}", 50000, 1000, UNIFORM, s), None))
            out.append((f"{a}-olmix-s{s}", arch, 0,
                        train_args(olmo_config, "config", f"{root}/olmix/s{s}", 50000, 1000, OLMIX_WEIGHTS[s], s), None))
            if include_opm:
                prefix, dep = f"{root}/prefix/s{s}", f"{a}-prefix-s{s}"
                out.append((dep, arch, 0, train_args(olmo_config, "config", prefix, 10000, 200, UNIFORM, s), None))
                for arm, w in (("opm", OPM_WEIGHTS[s]), ("ctrl", UNIFORM)):
                    out.append((f"{a}-{arm}-s{s}", arch, 10000,
                                train_args(prefix, "pretrained", f"{root}/{arm}/s{s}", 40000, 0, w, s), dep))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--only", default="", help="regex on job names")
    ap.add_argument("--olmo_config", default="allenai/DataDecide-c4-150M",
                    help="HF repo or local dir providing the 150M OLMo config")
    ap.add_argument("--include_opm", action="store_true", help="also include prefix/opm/ctrl continuation arms")
    ap.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT", ""), help="optional SLURM --account")
    ap.add_argument("--sbatch_extra", default="", help="extra sbatch options, space separated")
    a = ap.parse_args()
    ids = {}
    for name, arch, off, targs, dep in jobs(a.olmo_config, include_opm=a.include_opm):
        if a.only and not re.search(a.only, name):
            continue
        out_dir = Path(targs[targs.index("--output_dir") + 1])
        if (out_dir / "model.safetensors").exists():
            print(f"done already: {name}")
            continue
        cmd = ["sbatch", "--parsable", f"--job-name=olmix-{name}"]
        if a.account:
            cmd.append(f"--account={a.account}")
        cmd += a.sbatch_extra.split()
        if dep and dep in ids:
            cmd.append(f"--dependency=afterok:{ids[dep]}")
        cmd += ["scripts/olmix/train.sbatch", "--arch", arch, "--step_offset", str(off), *targs]
        post = ["sbatch", "--parsable", f"--job-name=olmix-post-{name}"]
        if a.account:
            post.append(f"--account={a.account}")
        post += ["scripts/olmix/post.sbatch", str(out_dir)]
        print(" ".join(cmd))
        if a.submit:
            ids[name] = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
            post.insert(2, f"--dependency=afterok:{ids[name]}")
            pid = subprocess.run(post, check=True, capture_output=True, text=True).stdout.strip()
            print(f"  -> {ids[name]} (post {pid})")


if __name__ == "__main__":
    main()
