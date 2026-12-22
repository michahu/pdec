import argparse
import itertools

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["prune", "diagnose", "extract"])
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--tasks", nargs="+", required=True)
ap.add_argument("--steps", nargs="+", required=True)
ap.add_argument("--coefs", nargs="+", default=["1e-3"])
ap.add_argument("--bos", choices=["none", "both", "only"], default="none")
ap.add_argument("--sets", default="", help="per-line overrides, e.g. batch_size=64,eval_batch_size=64")
a = ap.parse_args()
arms = {"none": a.arms, "both": a.arms + [f"bos/{x}" for x in a.arms], "only": [f"bos/{x}" for x in a.arms]}[a.bos]
for arm, t, s, c in itertools.product(arms, a.tasks, a.steps, a.coefs if a.kind == "prune" else ["-"]):
    print(a.kind, arm, t, s, c, a.sets)
