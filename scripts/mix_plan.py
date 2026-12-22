import argparse
import shlex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--policies", nargs="+", default=["uniform", "skillit"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sets", nargs="*", default=[])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--root", default="runs_mix")
    args = ap.parse_args()
    sets = " ".join(f"--set {shlex.quote(s)}" for s in args.sets)
    for spec in args.policies:
        tag, _, rest = spec.partition("=")
        pol, _, kw = (rest or tag).partition(":")
        pk = ""
        if kw:
            items = ", ".join(f"{k}: {v}" for k, v in (x.split("=") for x in kw.split(";")))
            pk = f"--set {shlex.quote('policy_kwargs={' + items + '}')}"
        for s in args.seeds:
            out = f"{args.root}/{args.exp}/{tag}/s{s}"
            cmd = (f"mkdir -p {out} && ( [ -f {out}/summary.json ] || python -m pdec.mix.train --config {args.config} "
                   f"--out {out} --set policy={pol} --set seed={s} {sets} {pk} > {out}/train.log 2>&1 )")
            if args.probe:
                cmd += f" && ( [ -f {out}/probe.json ] || python -m pdec.mix.probe {out} > {out}/probe.log 2>&1 )"
            print(cmd)


if __name__ == "__main__":
    main()
