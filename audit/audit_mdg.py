"""
audit/audit_mdg.py  --  RQ2 audit of LLM-CER's Misclustering Detection Guardrail (MDG).

Runs the REAL pipeline (scripts/run_pipeline.py main()) once, with mdg_check wrapped so every
record-set clustering the MDG judged is logged, then classifies each against ground truth.
It edits nothing in upstream-llmcer. Because it runs main(), this single run also produces the
B0 baseline metrics (final_results.txt) -- no separate baseline run is needed.

Run from the repo root (same env vars as the baseline run, plus SEED if you like):
    python audit/audit_mdg.py 2>&1 | tee logs/audit_cora.log
"""
import os, sys, json
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UP = os.path.join(ROOT, "upstream-llmcer")

LOG = []   # one entry per mdg_check call: (clusters snapshot, verdict)


# ----------------------------------------------------------------------------- pure helpers
def build_gt_lookup(id_by_index, ground_truth):
    """record row index -> ground-truth cluster key (unique singleton key if not in gt)."""
    gt_of_id = {}
    for cid, cluster in enumerate(ground_truth):
        for item in cluster:
            gt_of_id[str(item).strip()] = cid
    def gt_of(i):
        gid = id_by_index[i]
        return gt_of_id.get(gid, "singleton_" + gid)
    return gt_of


def partition_has_error(clusters, gt_of):
    """True if the predicted partition disagrees with ground truth on any pair of records."""
    ids = [r for c in clusters for r in c]
    pred_of = {r: pi for pi, c in enumerate(clusters) for r in c}
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if (pred_of[ids[a]] == pred_of[ids[b]]) != (gt_of(ids[a]) == gt_of(ids[b])):
                return True
    return False


def classify_miss(clusters, gt_of):
    """Why did the MDG accept a clustering that contains an error?
    over_merge_exempt : fewer than two non-empty clusters -> MDG returns True with no check
    singleton_exempt  : some singleton has a true match elsewhere in the set -> MDG skips singletons
    heuristic_miss    : otherwise (peers existed, min-intra vs max-inter rule did not fire)"""
    valid = [c for c in clusters if c]
    if len(valid) < 2:
        return "over_merge_exempt"
    for c in valid:
        if len(c) == 1:
            r = c[0]
            if any(gt_of(r) == gt_of(x) for d in valid if d is not c for x in d):
                return "singleton_exempt"
    return "heuristic_miss"


def summarize(log, gt_of):
    counts = defaultdict(int)
    for clusters, verdict in log:
        err = partition_has_error(clusters, gt_of)
        if verdict and err:
            counts["accepted_with_error_" + classify_miss(clusters, gt_of)] += 1
        elif verdict:
            counts["accepted_clean"] += 1
        elif err:
            counts["rejected_true_positive"] += 1
        else:
            counts["rejected_false_alarm"] += 1
    return dict(counts)


# ----------------------------------------------------------------------------- main
def main():
    sys.path.insert(0, UP)
    sys.path.insert(0, os.path.join(UP, "scripts"))

    import llmcer.llm_interaction as li
    from llmcer.clustering import mdg_check as real_mdg_check
    from llmcer.config import DATASET_PATH, GROUND_TRUTH_PATH
    from llmcer.data_utils import get_ground_truth
    from llmcer.id_utils import get_id_column
    import pandas as pd

    def logging_mdg_check(clusters, similarity_matrix):
        verdict = real_mdg_check(clusters, similarity_matrix)
        LOG.append(([list(c) for c in clusters], bool(verdict)))
        return verdict

    li.mdg_check = logging_mdg_check       # the name bound inside llm_interaction

    import run_pipeline                    # upstream scripts/run_pipeline.py
    run_pipeline.main()                    # full real pipeline -> prints FINAL METRICS REPORT

    data = pd.read_csv(DATASET_PATH, encoding="utf-8", encoding_errors="replace")
    id_col = get_id_column(data)
    id_by_index = {i: (str(data.iloc[i][id_col]).strip() if id_col else str(i)) for i in range(len(data))}
    gt_of = build_gt_lookup(id_by_index, get_ground_truth(GROUND_TRUTH_PATH))

    counts = summarize(LOG, gt_of)
    accepted = sum(v for k, v in counts.items() if k.startswith("accepted"))
    missed = sum(v for k, v in counts.items() if k.startswith("accepted_with_error"))

    print("\n" + "=" * 40 + "\nMDG AUDIT (RQ2)\n" + "=" * 40)
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"\nclusterings evaluated: {len(LOG)}")
    print(f"accepted by MDG: {accepted}")
    print(f"accepted but wrong (MISS): {missed}")
    if accepted:
        print(f"MDG miss rate among accepted: {missed / accepted:.3f}")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "audit_cora.json"), "w") as f:
        json.dump(counts, f, indent=2, sort_keys=True)
    with open(os.path.join(ROOT, "results", "audit_cora_log.jsonl"), "w") as f:
        for clusters, verdict in LOG:
            f.write(json.dumps({"clusters": clusters, "mdg_accepted": verdict}) + "\n")
    print("saved results/audit_cora.json and results/audit_cora_log.jsonl")


if __name__ == "__main__":
    main()
