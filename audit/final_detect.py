"""
audit/final_detect.py -- detection quality + BUDGETED ORACLE curves on the FINAL clustering. No LLM calls (warm cache).

(a) Can an embedding signal tell the 42 final singletons that HAVE true mates from the true singletons?
(b) Can it tell impure final clusters from pure ones? A cluster-SIZE baseline is included, because
    larger clusters are more likely impure; a signal must beat size to be useful.
(c) Budgeted oracle: repair only the top-k flagged items with a PERFECT repair action, vs random picks.
    This is an UPPER BOUND on what SUCR could gain at a budget of k repairs.

Run from repo root, same env vars + SEED + LLM_CACHE as before:
    python audit/final_detect.py 2>&1 | tee logs/final_detect.log
"""
import os, sys, json, random
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UP = os.path.join(ROOT, "upstream-llmcer")
sys.path.insert(0, HERE)
from audit_mdg import build_gt_lookup
from risk_offline import auroc


# ------------------------------------------------------------------ scores
def singleton_scores(clusters, S):
    """for each singleton record: {'max_link','best_cluster_mean'} (higher = looks more attachable)"""
    out = {}
    for i, c in enumerate(clusters):
        if len(c) != 1:
            continue
        r = c[0]
        max_link, best_mean = -1.0, -1.0
        for j, d in enumerate(clusters):
            if j == i:
                continue
            sims = [S[r][x] for x in d]
            max_link = max(max_link, max(sims))
            best_mean = max(best_mean, float(np.mean(sims)))
        out[r] = {"max_link": max_link, "best_cluster_mean": best_mean}
    return out


def cluster_scores(clusters, S):
    """for each cluster of size >= 2, keyed by min record id: size and cohesion gaps (higher = riskier)"""
    out = {}
    for c in clusters:
        if len(c) < 2:
            continue
        pw = [S[a][b] for a in c for b in c if a < b]
        out[min(c)] = {"size": float(len(c)), "cohesion_min": 1 - min(pw), "cohesion_mean": 1 - float(np.mean(pw))}
    return out


# ------------------------------------------------------------------ oracle repair actions
def repair_singletons(clusters, records, gt_of):
    clusters = [list(c) for c in clusters if c]
    for r in records:
        where = {x: i for i, c in enumerate(clusters) for x in c}
        i = where.get(r)
        if i is None or len(clusters[i]) != 1:
            continue
        mates = [x for x in where if x != r and gt_of(x) == gt_of(r)]
        if not mates:
            continue
        tgt = Counter(where[m] for m in mates).most_common(1)[0][0]
        if tgt != i:
            clusters[tgt].append(r); clusters[i] = []
    return [c for c in clusters if c]


def split_clusters(clusters, keys, gt_of):
    keys, out = set(keys), []
    for c in clusters:
        if c and len(c) >= 2 and min(c) in keys:
            g = defaultdict(list)
            for r in c:
                g[gt_of(r)].append(r)
            out.extend(g.values())
        elif c:
            out.append(list(c))
    return out


def budget_curve(items_by_score, all_items, apply_fn, scorer, base, ks, n_random=50, seed=0):
    """items_by_score: {score_name: [item,...] ranked best-first}. Returns dFP/dACC per k."""
    rng = random.Random(seed)
    res = {}
    for k in ks:
        row = {}
        for nme, ranked in items_by_score.items():
            sc = scorer(apply_fn(ranked[:k]))
            row[nme] = {"dACC": round(sc["ACC"] - base["ACC"], 4), "dFP": round(sc["FP"] - base["FP"], 4)}
        accs, fps = [], []
        for _ in range(n_random):
            sc = scorer(apply_fn(rng.sample(all_items, min(k, len(all_items)))))
            accs.append(sc["ACC"] - base["ACC"]); fps.append(sc["FP"] - base["FP"])
        row["random_mean"] = {"dACC": round(float(np.mean(accs)), 4), "dFP": round(float(np.mean(fps)), 4)}
        res[str(k)] = row
    return res


def analyze(final, S, gt_of, scorer, ks=(5, 10, 20, 30, 42), n_random=50):
    final = [list(c) for c in final if c]
    base = scorer(final)
    by_gt = defaultdict(list)
    for c in final:
        for r in c:
            by_gt[gt_of(r)].append(r)
    # (a) singletons
    ss = singleton_scores(final, S)
    has_mates = {r: int(len(by_gt[gt_of(r)]) > 1) for r in ss}
    recs = list(ss)
    out = {"baseline": base, "n_singletons": len(recs), "n_singletons_with_mates": sum(has_mates.values())}
    out["singleton_detection_auroc"] = {
        nme: auroc([ss[r][nme] for r in recs], [has_mates[r] for r in recs]) for nme in ["max_link", "best_cluster_mean"]}
    ranked = {nme: sorted(recs, key=lambda r: -ss[r][nme]) for nme in ["max_link", "best_cluster_mean"]}
    ks_s = [k for k in ks if k <= len(recs)] or [len(recs)]
    out["singleton_budget_curve"] = budget_curve(
        ranked, recs, lambda rs: repair_singletons(final, rs, gt_of), scorer, base, ks_s, n_random)
    # (b) clusters
    cs = cluster_scores(final, S)
    impure = {k: 0 for k in cs}
    for c in final:
        if len(c) >= 2 and len({gt_of(r) for r in c}) > 1:
            impure[min(c)] = 1
    keys = list(cs)
    out["n_clusters_size_ge2"] = len(keys); out["n_impure"] = sum(impure.values())
    out["cluster_impurity_auroc"] = {
        nme: auroc([cs[k][nme] for k in keys], [impure[k] for k in keys]) for nme in ["size", "cohesion_min", "cohesion_mean"]}
    rankedc = {nme: sorted(keys, key=lambda k: -cs[k][nme]) for nme in ["size", "cohesion_min", "cohesion_mean"]}
    ks_c = [k for k in ks if k <= len(keys)] or [len(keys)]
    out["cluster_split_budget_curve"] = budget_curve(
        rankedc, keys, lambda ks_: split_clusters(final, ks_, gt_of), scorer, base, ks_c, n_random)
    return out


def main():
    sys.path.insert(0, UP); sys.path.insert(0, os.path.join(UP, "scripts"))
    import pandas as pd
    import run_pipeline
    cap = {}
    real = run_pipeline.run_blocks
    def wrapper(*a, **k):
        res = real(*a, **k); cap["final"] = res[0]; cap["S"] = np.asarray(a[1]); return res
    run_pipeline.run_blocks = wrapper
    run_pipeline.main()

    from llmcer.config import DATASET_PATH, GROUND_TRUTH_PATH
    from llmcer.data_utils import get_ground_truth
    from llmcer.id_utils import get_id_column
    from llmcer.metrics import calculate_acc, calculate_fp_measure
    data = pd.read_csv(DATASET_PATH, encoding="utf-8", encoding_errors="replace")
    id_col = get_id_column(data)
    id_by_index = {i: (str(data.iloc[i][id_col]).strip() if id_col else str(i)) for i in range(len(data))}
    gt = get_ground_truth(GROUND_TRUTH_PATH)
    gt_of = build_gt_lookup(id_by_index, gt)
    gt_ids = {str(x).strip() for c in gt for x in c}
    gt_aug = [list(c) for c in gt] + [[i] for i in id_by_index.values() if i not in gt_ids]

    def scorer(clusters):
        ids = [[id_by_index[r] for r in c] for c in clusters]
        return {"ACC": calculate_acc(gt_aug, ids), "FP": calculate_fp_measure(gt_aug, ids)}

    res = analyze(cap["final"], cap["S"], gt_of, scorer)
    res["baseline"] = {k: round(v, 4) for k, v in res["baseline"].items()}
    print("\n" + "=" * 40 + "\nFINAL-LEVEL DETECTION + BUDGETED ORACLE\n" + "=" * 40)
    print(json.dumps(res, indent=2))
    with open(os.path.join(ROOT, "results", "final_detect_cora.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("saved results/final_detect_cora.json")


if __name__ == "__main__":
    main()
