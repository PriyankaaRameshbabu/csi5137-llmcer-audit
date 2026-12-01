"""
audit/headroom.py -- ORACLE headroom for SUCR on the FINAL clustering. No new LLM calls if the cache is warm.

Question: if repair were perfect, how much could FP-measure / ACC improve over B0?
That is the ceiling any SUCR variant can reach. If the ceiling is below run-to-run noise
(~0.013 ACC / ~0.008 FP between your two baseline runs), SUCR cannot show a gain on Cora.

Scenarios (oracle = uses ground truth, so these are upper bounds, not achievable results):
  S0 baseline                 : should reproduce your B0 numbers
  S1 oracle singleton-reattach: every final singleton that has true mates elsewhere joins the
                                predicted cluster holding most of its mates
  S2 oracle impure-split      : every predicted cluster is split by ground truth (kills over-merges)
  S3 both (S2 then S1)

Run from repo root with the SAME env vars + SEED + LLM_CACHE as the audit run:
    python audit/headroom.py 2>&1 | tee logs/headroom.log
"""
import os, sys, json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UP = os.path.join(ROOT, "upstream-llmcer")
sys.path.insert(0, HERE)
from audit_mdg import build_gt_lookup


def oracle_singleton_reattach(clusters, gt_of):
    clusters = [list(c) for c in clusters if c]
    where = {r: i for i, c in enumerate(clusters) for r in c}
    by_gt = defaultdict(list)
    for r in where:
        by_gt[gt_of(r)].append(r)
    moved = 0
    for i, c in enumerate(list(clusters)):
        if len(c) != 1:
            continue
        r = c[0]
        mates = [m for m in by_gt[gt_of(r)] if m != r]
        if not mates:
            continue
        tgt = Counter(where[m] for m in mates).most_common(1)[0][0]
        if tgt == i:
            continue
        clusters[tgt].append(r); clusters[i] = []; where[r] = tgt; moved += 1
    return [c for c in clusters if c], moved


def oracle_impure_split(clusters, gt_of):
    out, split = [], 0
    for c in clusters:
        groups = defaultdict(list)
        for r in c:
            groups[gt_of(r)].append(r)
        if len(groups) > 1:
            split += 1
        out.extend(groups.values())
    return out, split


def structure_stats(clusters, gt_of):
    where = {r: i for i, c in enumerate(clusters) for r in c}
    by_gt = defaultdict(list)
    for r in where:
        by_gt[gt_of(r)].append(r)
    singles_with_mates = sum(1 for c in clusters if len(c) == 1 and len(by_gt[gt_of(c[0])]) > 1)
    impure = sum(1 for c in clusters if len({gt_of(r) for r in c}) > 1)
    return dict(n_clusters=len(clusters), final_singletons=sum(1 for c in clusters if len(c) == 1),
                singletons_with_true_mates=singles_with_mates, impure_clusters=impure)


def main():
    sys.path.insert(0, UP); sys.path.insert(0, os.path.join(UP, "scripts"))
    import pandas as pd
    import run_pipeline
    captured = {}
    real_run_blocks = run_pipeline.run_blocks
    def capture(*a, **k):
        res = real_run_blocks(*a, **k); captured["final"] = res[0]; return res
    run_pipeline.run_blocks = capture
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

    def score(clusters):
        ids = [[id_by_index[r] for r in c] for c in clusters]
        return {"ACC": round(calculate_acc(gt_aug, ids), 4), "FP": round(calculate_fp_measure(gt_aug, ids), 4)}

    final = [list(c) for c in captured["final"] if c]
    s1, moved = oracle_singleton_reattach(final, gt_of)
    s2, split = oracle_impure_split(final, gt_of)
    s3, moved3 = oracle_singleton_reattach(s2, gt_of)
    res = {
        "structure_of_final_clustering": structure_stats(final, gt_of),
        "S0_baseline": score(final),
        "S1_oracle_singleton_reattach": {**score(s1), "records_moved": moved},
        "S2_oracle_impure_split": {**score(s2), "clusters_split": split},
        "S3_both": {**score(s3), "records_moved_after_split": moved3},
    }
    b = res["S0_baseline"]
    for k in ["S1_oracle_singleton_reattach", "S2_oracle_impure_split", "S3_both"]:
        res[k]["delta_ACC"] = round(res[k]["ACC"] - b["ACC"], 4)
        res[k]["delta_FP"] = round(res[k]["FP"] - b["FP"], 4)
    print("\n" + "=" * 40 + "\nORACLE HEADROOM\n" + "=" * 40)
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "headroom_cora.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("saved results/headroom_cora.json")


if __name__ == "__main__":
    main()
