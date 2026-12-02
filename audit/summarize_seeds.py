"""
audit/summarize_seeds.py -- pool the 3 seeded baselines and the real-LLM repair prototype results.
Baseline ACC/FP come from the 'baseline' field of each results/repair_proto_seed{0,1,2}.json
(final_results.txt holds the final CLUSTERS, not metrics). API-call counts are parsed from the logs.
Run from repo root:  python audit/summarize_seeds.py 2>&1 | tee logs/summary_seeds.log
"""
import os, re, json, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)
LOGS = {0: "audit_cora.log", 1: "repair_proto_seed1.log", 2: "repair_proto_seed2.log"}


def read_calls(seed):
    p = os.path.join(ROOT, "logs", LOGS[seed])
    if not os.path.exists(p):
        return None
    m = re.search(r"Total API Calls:\s*(\d+)", open(p, errors="replace").read())
    return int(m.group(1)) if m else None


def mean_range(xs):
    xs = np.asarray(xs, float)
    return f"{xs.mean():+.4f}  [{xs.min():+.4f}, {xs.max():+.4f}]"


def main():
    runs = {}
    for sd in (0, 1, 2):
        p = R(f"repair_proto_seed{sd}.json")
        if os.path.exists(p):
            runs[sd] = json.load(open(p))
        else:
            print(f"MISSING {p}")
    print("== Baseline B0 per seed (from repair_proto json 'baseline'; calls from logs) ==")
    for sd in sorted(runs):
        print(f"seed {sd}: ACC {runs[sd]['baseline']['ACC']}  FP {runs[sd]['baseline']['FP']}  API calls {read_calls(sd)}")
    if len(runs) >= 2:
        for m in ("ACC", "FP"):
            v = [runs[sd]["baseline"][m] for sd in runs]
            print(f"{m}: mean {np.mean(v):.4f}  range {min(v):.4f}-{max(v):.4f}  spread {max(v)-min(v):.4f}")

    print(f"\n== Real-LLM repair prototype, {len(runs)} seed file(s): {sorted(runs)} ==")
    print("(delta vs that seed's own baseline; value [min, max] across seeds)")
    for k in ("5", "10", "20"):
        print(f"\n-- k = {k} repairs")
        for name in ("size", "cohesion_min"):
            for m in ("dACC", "dFP"):
                xs = [runs[sd][name][k][m] for sd in runs if k in runs[sd].get(name, {})]
                if xs:
                    print(f"{name:13s} {m}: {mean_range(xs)}")
        for m in ("dACC", "dFP"):
            xs = [runs[sd]["random"][r][k][m] for sd in runs for r in runs[sd].get("random", {})]
            if xs:
                print(f"{'random(all)':13s} {m}: {mean_range(xs)}   (n={len(xs)} draws)")
        helped = sum(runs[sd]["size"][k]["split_helped"] for sd in runs)
        hurt = sum(runs[sd]["size"][k]["split_hurt"] for sd in runs)
        sel = sum(runs[sd]["size"][k]["selected_impure"] for sd in runs)
        spl = sum(runs[sd]["size"][k]["clusters_split"] for sd in runs)
        print(f"size ranking, summed over seeds: impure selected {sel}, splits {spl}, helped {helped}, hurt {hurt}, "
              f"calls {[runs[sd]['size'][k]['api_calls'] for sd in runs]}")


if __name__ == "__main__":
    main()
