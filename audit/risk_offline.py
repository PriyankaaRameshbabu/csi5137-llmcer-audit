"""
audit/risk_offline.py -- B3-style offline test of the structural risk signals. NO LLM calls.

Question: among clusterings the MDG ACCEPTED, do embedding-derived signals separate the ones
with real errors from the clean ones? Reads results/audit_cora_log.jsonl (written by audit_mdg.py).

Signals per clustering (higher = riskier):
  margin   m : max over records with peers of (max_inter - min_intra). For accepted clusterings
               this is <= 0 by construction (that is exactly the MDG's rule), so it only RANKS.
  singleton s: max similarity of a singleton record to any other record in the set (MDG skips these).
  cohesion c : 1 - min pairwise similarity inside the least cohesive cluster (works with ONE cluster).
Split is by record-set (so regeneration attempts of the same set never straddle val/test).
Weights are chosen on the validation half only; test AUROC is reported once.

Run from repo root (same env vars as before):  python audit/risk_offline.py
"""
import os, sys, json, itertools, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UP = os.path.join(ROOT, "upstream-llmcer")
sys.path.insert(0, HERE)
from audit_mdg import build_gt_lookup, partition_has_error, classify_miss


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties = 0.5. labels: 1 = has error."""
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def signals(clusters, S):
    """returns (margin, singleton, cohesion_min, cohesion_mean, has_singleton, n_clusters)"""
    valid = [c for c in clusters if c]
    m_vals, s_vals, cmin, cmean = [], [], [], []
    for i, c in enumerate(valid):
        others = [x for j, d in enumerate(valid) if j != i for x in d]
        for r in c:
            peers = [S[r][x] for x in c if x != r]
            inter = max((S[r][x] for x in others), default=None)
            if peers and inter is not None:
                m_vals.append(inter - min(peers))
            if len(c) == 1 and inter is not None:
                s_vals.append(inter)
        if len(c) >= 2:
            pw = [S[a][b] for a in c for b in c if a < b]
            cmin.append(1.0 - min(pw))
            cmean.append(1.0 - float(np.mean(pw)))
    return (max(m_vals) if m_vals else -1.0,       # undefined margin ranks LOWEST (was 0.0 = highest)
            max(s_vals) if s_vals else 0.0,
            max(cmin) if cmin else 0.0,
            max(cmean) if cmean else 0.0,
            int(any(len(c) == 1 for c in valid)),
            len(valid))


def analyze(log, S, gt_of, seed=0):
    rows = []
    for clusters, accepted in log:
        if not accepted:
            continue
        err = partition_has_error(clusters, gt_of)
        kind = classify_miss(clusters, gt_of) if err else "clean"
        key = zlib.crc32(json.dumps(sorted(r for c in clusters for r in c)).encode()) ^ seed
        rows.append(dict(sig=signals(clusters, S), err=int(err), kind=kind, val=(key % 2 == 0)))
    A = np.array([r["sig"] for r in rows], float)
    X = A[:, :4]; has_single = A[:, 4].astype(bool); ncl = A[:, 5].astype(int)
    y = np.array([r["err"] for r in rows]); kinds = np.array([r["kind"] for r in rows])
    isval = np.array([r["val"] for r in rows])
    names = ["margin", "singleton", "cohesion_min", "cohesion_mean"]
    out = {"n_accepted": len(rows), "n_error": int(y.sum()), "n_val": int(isval.sum()),
           "n_test": int((~isval).sum()), "auroc_single_signal": {}}
    for k, nme in enumerate(names):
        out["auroc_single_signal"][nme] = {
            "all": auroc(X[:, k], y), "val": auroc(X[isval, k], y[isval]),
            "test": auroc(X[~isval, k], y[~isval])}
    # strata: removes the "has a singleton at all" / "is a single cluster" confounds
    strata = {"contains_singleton": has_single,
              "single_cluster": ncl == 1,
              "multi_cluster_no_singleton": (ncl >= 2) & ~has_single}
    out["auroc_within_stratum"] = {}
    for nm, mask in strata.items():
        e = int(y[mask].sum())
        out["auroc_within_stratum"][nm] = {"n": int(mask.sum()), "n_err": e, **{
            names[k]: auroc(X[mask, k], y[mask]) for k in range(4)}}
    out["auroc_by_miss_type_vs_clean"] = {}
    for kd in ["over_merge_exempt", "singleton_exempt", "heuristic_miss"]:
        sel = (kinds == "clean") | (kinds == kd)
        if (kinds == kd).sum():
            out["auroc_by_miss_type_vs_clean"][kd] = {"n_err": int((kinds == kd).sum()), **{
                names[k]: auroc(X[sel, k], (kinds[sel] == kd).astype(int)) for k in range(4)}}
    lo, hi = X[isval].min(0), X[isval].max(0)
    Xn = (X - lo) / np.where(hi - lo == 0, 1, hi - lo)
    best, bw = -1, None
    for w in itertools.product([0, 1, 2], repeat=4):
        if sum(w) == 0:
            continue
        a_ = auroc(Xn[isval] @ np.array(w), y[isval])
        if a_ == a_ and a_ > best:
            best, bw = a_, w
    out["combined"] = {"weights(margin,singleton,cohesion_min,cohesion_mean)": bw, "val_auroc": best,
                       "test_auroc": auroc(Xn[~isval] @ np.array(bw), y[~isval])}
    return out


def main():
    sys.path.insert(0, UP)
    import pandas as pd
    from llmcer.config import DATASET_PATH, GROUND_TRUTH_PATH
    from llmcer.data_utils import get_ground_truth
    from llmcer.id_utils import get_id_column
    from llmcer.vectorization import cal_total_simi_vector

    _, S, _ = cal_total_simi_vector(DATASET_PATH)
    S = np.asarray(S)
    print("similarity matrix: nan =", int(np.isnan(S).sum()), " min/max =", float(np.nanmin(S)), float(np.nanmax(S)))
    data = pd.read_csv(DATASET_PATH, encoding="utf-8", encoding_errors="replace")
    id_col = get_id_column(data)
    id_by_index = {i: (str(data.iloc[i][id_col]).strip() if id_col else str(i)) for i in range(len(data))}
    gt_of = build_gt_lookup(id_by_index, get_ground_truth(GROUND_TRUTH_PATH))

    log = []
    with open(os.path.join(ROOT, "results", "audit_cora_log.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            log.append((d["clusters"], d["mdg_accepted"]))
    res = analyze(log, S, gt_of)
    print(json.dumps(res, indent=2))
    with open(os.path.join(ROOT, "results", "risk_offline.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("saved results/risk_offline.json")


if __name__ == "__main__":
    main()
