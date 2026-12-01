"""
audit/repair_proto.py -- REAL-LLM prototype: does verifying the largest final clusters actually help?

For each selected final cluster (ranked by a score), pick <= 9 diverse representatives (farthest-first),
re-cluster them with the repo's own in_context_cluster (real LLM calls, cached), and if the LLM splits them,
assign every non-representative member to the sub-cluster of its most similar representative.
Reports REAL dACC / dFP vs the baseline after the top 5 / 10 / 20 repairs, for several rankings:
  size (largest first), cohesion_min (least cohesive first), random (3 seeds, control).
Cost: <= 20 LLM calls per ranking (a few minutes; calls are cached in LLM_CACHE).

Run from the repo root:   source env.sh && python audit/repair_proto.py 2>&1 | tee logs/repair_proto.log
Ollama must be running (new prompts are NOT in the cache).
"""
import os, sys, json, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UP = os.path.join(ROOT, "upstream-llmcer")
sys.path.insert(0, HERE)
from audit_mdg import build_gt_lookup


def pick_representatives(cluster, S, max_size=9):
    """all members if small; else farthest-first traversal starting from the medoid."""
    c = list(cluster)
    if len(c) <= max_size:
        return c
    sub = np.array([[S[a][b] for b in c] for a in c])
    chosen = [int(np.argmax(sub.mean(axis=1)))]
    while len(chosen) < max_size:
        best_sim = sub[:, chosen].max(axis=1)           # similarity to nearest chosen
        best_sim[chosen] = np.inf
        chosen.append(int(np.argmin(best_sim)))         # least similar to anything chosen
    return [c[i] for i in chosen]


def repair_cluster(cluster, S, df, llm_fn, max_size=9):
    """returns (list_of_new_clusters, stats, failed). Never drops or duplicates a record.
    failed=True when the LLM answer is unusable: the wrapper's fallback returns all singletons, which
    must NOT be read as 'the LLM split this cluster' (that would shatter it)."""
    reps = pick_representatives(cluster, S, max_size)
    local, st = llm_fn(reps, df, S)
    repset = set(reps)
    local = [[r for r in lc if r in repset] for lc in local]
    local = [lc for lc in local if lc]
    seen = {r for lc in local for r in lc}
    for r in reps:                                        # safety: cover every rep exactly once
        if r not in seen:
            local.append([r])
    if len(reps) >= 4 and len(local) == len(reps):        # all singletons = failed/fallback call
        return [list(cluster)], st, True
    if len(local) <= 1:
        return [list(cluster)], st, False                 # LLM agrees it is one entity: unchanged
    groups = [list(lc) for lc in local]
    for x in cluster:
        if x in repset:
            continue
        j = max(range(len(groups)), key=lambda g: max(S[x][r] for r in local[g]))
        groups[j].append(x)
    assert sorted(r for g in groups for r in g) == sorted(cluster), "repair changed the record set"
    return groups, st, False


def pair_errors(groups, gt_of):
    """misclassified record pairs among the records of these groups (lower = better)"""
    lab = {r: i for i, g in enumerate(groups) for r in g}
    rs = sorted(lab); e = 0
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            if (lab[rs[i]] == lab[rs[j]]) != (gt_of(rs[i]) == gt_of(rs[j])):
                e += 1
    return e


def run_ranking(final, ranked_keys, ks, S, df, llm_fn, scorer, base, max_size=9, gt_of=None):
    """repair clusters in ranked order; report cumulative metrics after each k in ks."""
    state = {min(c): [list(c)] for c in final if c}       # original-cluster key -> its current pieces
    calls, t, n_split, rows = 0, 0.0, 0, {}
    diag = dict(selected_impure=0, failed_calls=0, llm_unchanged=0, split_helped=0, split_hurt=0, split_neutral=0)
    for i, key in enumerate(ranked_keys[: max(ks)], start=1):
        orig = state[key][0]
        groups, st, failed = repair_cluster(orig, S, df, llm_fn, max_size)
        calls += st.get("api_calls", 0); t += st.get("time", 0.0)
        if gt_of is not None and len({gt_of(r) for r in orig}) > 1:
            diag["selected_impure"] += 1
        if failed:
            diag["failed_calls"] += 1
        elif len(groups) == 1:
            diag["llm_unchanged"] += 1
        else:
            state[key] = groups; n_split += 1
            if gt_of is not None:
                d = pair_errors(groups, gt_of) - pair_errors([orig], gt_of)
                diag["split_helped" if d < 0 else "split_hurt" if d > 0 else "split_neutral"] += 1
        if i in ks:
            sc = scorer([g for pieces in state.values() for g in pieces])
            rows[str(i)] = {"dACC": round(sc["ACC"] - base["ACC"], 4), "dFP": round(sc["FP"] - base["FP"], 4),
                            "clusters_split": n_split, "api_calls": calls, "llm_time_s": round(t, 1), **diag}
    return rows


def rank_keys(final, S, how, seed=0):
    keys = [c for c in final if len(c) >= 2]
    if how == "size":
        keys.sort(key=lambda c: (-len(c), min(c)))
    elif how == "cohesion_min":
        keys.sort(key=lambda c: (-(1 - min(S[a][b] for a in c for b in c if a < b)), min(c)))
    elif how == "random":
        random.Random(seed).shuffle(keys)
    return [min(c) for c in keys]


def main():
    sys.path.insert(0, UP); sys.path.insert(0, os.path.join(UP, "scripts"))
    import pandas as pd
    import run_pipeline
    cap = {}
    real = run_pipeline.run_blocks
    def wrapper(*a, **k):
        res = real(*a, **k)
        cap["final"] = res[0]; cap["S"] = np.asarray(a[1]); cap["df"] = a[3]; return res
    run_pipeline.run_blocks = wrapper
    run_pipeline.main()

    from llmcer.config import DATASET_PATH, GROUND_TRUTH_PATH
    from llmcer.data_utils import get_ground_truth
    from llmcer.id_utils import get_id_column
    from llmcer.llm_interaction import in_context_cluster
    from llmcer.metrics import calculate_acc, calculate_fp_measure
    data = pd.read_csv(DATASET_PATH, encoding="utf-8", encoding_errors="replace")
    id_col = get_id_column(data)
    id_by_index = {i: (str(data.iloc[i][id_col]).strip() if id_col else str(i)) for i in range(len(data))}
    gt = get_ground_truth(GROUND_TRUTH_PATH)
    gt_ids = {str(x).strip() for c in gt for x in c}
    gt_aug = [list(c) for c in gt] + [[i] for i in id_by_index.values() if i not in gt_ids]

    def scorer(clusters):
        ids = [[id_by_index[r] for r in c] for c in clusters]
        return {"ACC": calculate_acc(gt_aug, ids), "FP": calculate_fp_measure(gt_aug, ids)}

    gt_of = build_gt_lookup(id_by_index, gt)
    final = [list(c) for c in cap["final"] if c]
    base = scorer(final)
    print("baseline:", {k: round(v, 4) for k, v in base.items()})
    ks = (5, 10, 20)
    res = {"baseline": {k: round(v, 4) for k, v in base.items()}, "ks": list(ks)}
    for how in ["size", "cohesion_min"]:
        print(f"-- ranking: {how}", flush=True)
        res[how] = run_ranking(final, rank_keys(final, cap["S"], how), ks, cap["S"], cap["df"],
                               in_context_cluster, scorer, base, gt_of=gt_of)
        print(json.dumps(res[how]), flush=True)
    res["random"] = {}
    for seed in (0, 1, 2):
        print(f"-- ranking: random seed {seed}", flush=True)
        res["random"][str(seed)] = run_ranking(final, rank_keys(final, cap["S"], "random", seed), ks,
                                               cap["S"], cap["df"], in_context_cluster, scorer, base, gt_of=gt_of)
        print(json.dumps(res["random"][str(seed)]), flush=True)
    print("\n" + "=" * 40 + "\nREAL-LLM REPAIR PROTOTYPE\n" + "=" * 40)
    print(json.dumps(res, indent=2))
    with open(os.path.join(ROOT, "results", "repair_proto_cora.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("saved results/repair_proto_cora.json")


if __name__ == "__main__":
    main()
