"""Generate documentation-only SVG charts from saved experiment JSON.

This script is intentionally offline: it imports only Python's standard library,
reads existing result files, and writes SVG files under docs/figures/.
"""

import hashlib
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COLORS = {
    "navy": "#19324a",
    "blue": "#4679a8",
    "teal": "#168c88",
    "coral": "#c45a52",
    "amber": "#d89a2b",
    "gray": "#667788",
    "light": "#e9eef2",
    "grid": "#d4dde4",
    "text": "#243746",
}


def load_json(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256_lf(path):
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def validate_sources():
    summary = load_json("results/er_final/experiment_summary.json")
    validation = load_json(
        "results/er_final/validate_seed0/metric_validation.json"
    )
    validation_manifest = load_json(
        "results/er_final/validate_seed0/manifest.json"
    )
    dataset_hash = hashlib.sha256(
        (ROOT / "llmcer_modified/datasets/cora/cora.csv").read_bytes()
    ).hexdigest()
    gt_hash = hashlib.sha256(
        (ROOT / "llmcer_modified/datasets/cora/gt.csv").read_bytes()
    ).hexdigest()
    baseline_hash = sha256_lf(ROOT / "results/B0_cora_seed0.txt")
    expected = (
        validation_manifest["dataset_sha256"],
        validation_manifest["gt_sha256"],
        validation_manifest["partition_sha256"],
    )
    if expected != (dataset_hash, gt_hash, baseline_hash):
        raise ValueError("Saved baseline manifest digests do not match local inputs")
    if (
        summary["dataset_sha256"] != dataset_hash
        or summary["ground_truth_sha256"] != gt_hash
        or summary["baseline_partition_sha256"] != baseline_hash
    ):
        raise ValueError("Experiment summary digests do not match local inputs")

    baseline = validation["all_records_missing_gt_as_singletons"]
    for metric in ("acc", "fp_measure", "pairwise_f1"):
        if abs(baseline[metric] - summary["metric_validation"]["baseline_seed0_full"][metric]) > 1e-12:
            raise ValueError("Baseline summary and validation values disagree")

    no_mdg = load_json(
        "results/er_final/no_mdg_seed0/independent_validation/metric_validation.json"
    )["all_records_missing_gt_as_singletons"]
    for metric, summary_key in (
        ("acc", "acc"),
        ("fp_measure", "fp_measure"),
        ("pairwise_f1", "pairwise_f1"),
    ):
        if abs(no_mdg[metric] - summary["no_mdg_seed0"][summary_key]) > 1e-12:
            raise ValueError("No-MDG summary and validation values disagree")

    for name in (
        "singleton_maxlink_b20_s0",
        "singleton_random0_b20_s0",
        "singleton_random1_b20_s0",
        "singleton_random2_b20_s0",
    ):
        manifest = load_json(f"results/er_final/{name}/manifest.json")
        status = load_json(f"results/er_final/{name}/status.json")
        if manifest["budget"] != 20 or status["status"] != "complete" or status["actual_requests"] != 20:
            raise ValueError(f"{name} is not a completed 20-request run")
        if manifest["partition_sha256"] != validation_manifest["partition_sha256"]:
            raise ValueError(f"{name} does not use the validated baseline partition")
        if (
            manifest["dataset_sha256"] != dataset_hash
            or manifest["gt_sha256"] != gt_hash
            or manifest["model"] != "llama3.1-8k"
        ):
            raise ValueError(f"{name} does not match the saved dataset/model provenance")

    audit = load_json("results/audit_cora.json")
    if sum(audit.values()) != 465:
        raise ValueError("Saved MDG audit counts do not sum to 465 decisions")


def text(x, y, value, size=15, fill=None, weight="normal", anchor="start"):
    fill = fill or COLORS["text"]
    return (
        f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="{fill}">{html.escape(str(value))}</text>'
    )


def shell(title, description, width, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f"<title>{html.escape(title)}</title><desc>{html.escape(description)}</desc>"
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f"{body}</svg>\n"
    )


def write_svg(filename, title, description, width, height, body):
    (OUT / filename).write_text(
        shell(title, description, width, height, body), encoding="utf-8"
    )


def comparison_chart():
    data = load_json("results/er_final/experiment_summary.json")
    baseline = data["metric_validation"]["baseline_seed0_full"]
    no_mdg = data["no_mdg_seed0"]
    metrics = [
        ("ACC", baseline["acc"], no_mdg["acc"]),
        ("FP-measure", baseline["fp_measure"], no_mdg["fp_measure"]),
        ("Pairwise F1", baseline["pairwise_f1"], no_mdg["pairwise_f1"]),
    ]
    width, height = 1000, 500
    left, top, chart_w, chart_h = 90, 100, 800, 280
    body = [text(50, 42, "Seed-0 ablation: MDG and no MDG", 24, COLORS["navy"], "bold")]
    body.append(text(50, 72, "Scores on 1,295 records; descriptive single-seed comparison", 15, COLORS["gray"]))
    for tick in (0, 0.25, 0.5, 0.75, 1):
        y = top + chart_h * (1 - tick)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="{COLORS["grid"]}"/>')
        body.append(text(left - 14, y + 5, f"{tick:.2f}", 12, COLORS["gray"], anchor="end"))
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="{COLORS["gray"]}"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="{COLORS["gray"]}"/>')
    body.append(text(30, top + chart_h / 2, "Score", 14, COLORS["gray"]))
    for idx, (label, before, after) in enumerate(metrics):
        center = left + chart_w * (idx + 0.5) / len(metrics)
        for offset, value, color in ((-24, before, COLORS["blue"]), (24, after, COLORS["teal"])):
            bar_h = chart_h * value
            x = center + offset - 17
            y = top + chart_h - bar_h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="34" height="{bar_h:.1f}" rx="3" fill="{color}"/>')
            body.append(text(x + 17, y - 8, f"{value:.3f}", 12, color, "bold", "middle"))
        body.append(text(center, top + chart_h + 28, label, 14, COLORS["text"], "bold", "middle"))
    body.append(f'<rect x="320" y="438" width="14" height="14" fill="{COLORS["blue"]}"/>')
    body.append(text(341, 451, "MDG ON", 13))
    body.append(f'<rect x="440" y="438" width="14" height="14" fill="{COLORS["teal"]}"/>')
    body.append(text(461, 451, "MDG OFF", 13))
    write_svg(
        "seed0-ablation.svg",
        "Seed-0 baseline and no-MDG comparison",
        "Grouped bars show ACC, FP-measure and pairwise F1 for the saved seed-0 MDG and no-MDG runs. The y-axis runs from zero to one.",
        width,
        height,
        "".join(body),
    )


def horizontal_panel(body, title, rows, x, y, width, scale_max):
    body.append(text(x, y, title, 18, COLORS["navy"], "bold"))
    label_w, bar_w = 250, width - 350
    row_y = y + 42
    for label, value, denominator, color in rows:
        body.append(text(x, row_y + 15, label, 13))
        fill_w = bar_w * value / scale_max
        body.append(f'<rect x="{x + label_w}" y="{row_y}" width="{bar_w}" height="22" rx="3" fill="{COLORS["light"]}"/>')
        body.append(f'<rect x="{x + label_w}" y="{row_y}" width="{fill_w:.1f}" height="22" rx="3" fill="{color}"/>')
        body.append(text(x + label_w + bar_w + 12, row_y + 16, f"{value} / {denominator}", 13, COLORS["text"], "bold"))
        row_y += 37


def mdg_chart():
    counts = load_json("results/audit_cora.json")
    categories = [
        ("Accepted, clean", counts["accepted_clean"], COLORS["teal"]),
        ("Accepted, erroneous", sum(v for k, v in counts.items() if k.startswith("accepted_with_error")), COLORS["coral"]),
        ("Rejected, false alarm", counts["rejected_false_alarm"], COLORS["amber"]),
        ("Rejected, true positive", counts["rejected_true_positive"], COLORS["blue"]),
    ]
    miss = [
        ("Over-merge exemption", counts["accepted_with_error_over_merge_exempt"], COLORS["coral"]),
        ("Singleton exemption", counts["accepted_with_error_singleton_exempt"], COLORS["amber"]),
        ("Heuristic miss", counts["accepted_with_error_heuristic_miss"], COLORS["gray"]),
    ]
    width, height = 1000, 490
    body = [text(48, 42, "MDG decision audit", 24, COLORS["navy"], "bold")]
    body.append(text(48, 70, "Counts from saved audit_cora.json; panels use distinct denominators", 14, COLORS["gray"]))
    horizontal_panel(body, "All audited decisions (n = 465)", [(n, v, 465, c) for n, v, c in categories], 55, 116, 870, 180)
    horizontal_panel(body, "Accepted erroneous decisions (n = 135)", [(n, v, 135, c) for n, v, c in miss], 55, 326, 870, 135)
    write_svg(
        "mdg-audit.svg",
        "MDG audit counts",
        "The first panel divides clean accepted, erroneous accepted, false alarm and true positive decisions by 465. The second divides accepted-error categories by 135.",
        width,
        height,
        "".join(body),
    )


def retrieval_chart():
    result = load_json("results/er_final/retrieval_seed0/retrieval.json")
    counts = result["counts"]
    rows = [
        ("Sources with any true mate", counts["any_true_mate"], result["source_count"]),
        ("Eligible true mate", counts["eligible_true_mate"], counts["any_true_mate"]),
        ("Top-two candidate hit", counts["top2_hit"], counts["eligible_true_mate"]),
        ("Representative hit", counts["representative_hit"], counts["eligible_true_mate"]),
        ("Safe unique destination", counts["safe_unique_target"], result["source_count"]),
    ]
    width, height = 1000, 530
    left, top, bar_w = 290, 126, 450
    body = [text(48, 42, "Singleton retrieval: candidate coverage is not destination safety", 22, COLORS["navy"], "bold")]
    body.append(text(48, 70, "Seed 0; every bar shows its numerator and denominator", 14, COLORS["gray"]))
    for i, (label, value, denominator) in enumerate(rows):
        y = top + i * 44
        fraction = value / denominator
        body.append(text(55, y + 17, label, 14))
        body.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="24" rx="3" fill="{COLORS["light"]}"/>')
        body.append(f'<rect x="{left}" y="{y}" width="{bar_w * fraction:.1f}" height="24" rx="3" fill="{COLORS["blue"] if i < 4 else COLORS["coral"]}"/>')
        body.append(text(left + bar_w + 15, y + 17, f"{value}/{denominator} ({fraction * 100:.1f}%)", 13, COLORS["text"], "bold"))
    body.append(text(55, 365, "AUROC by prediction target", 17, COLORS["navy"], "bold"))
    aucs = [
        ("Any true mate", result["auc_any_true_mate"], COLORS["blue"]),
        ("Safe unique target", result["auc_safe_unique_target"], COLORS["coral"]),
    ]
    auc_left, auc_top, auc_width, auc_height = 290, 390, 450, 90
    for tick in (0, 0.5, 1):
        x = auc_left + tick * auc_width
        body.append(f'<line x1="{x:.1f}" y1="{auc_top}" x2="{x:.1f}" y2="{auc_top + auc_height}" stroke="{COLORS["grid"]}"/>')
        body.append(text(x, auc_top + auc_height + 20, f"{tick:.1f}", 11, COLORS["gray"], anchor="middle"))
    for i, (label, value, color) in enumerate(aucs):
        y = auc_top + 12 + i * 38
        body.append(text(55, y + 15, label, 14))
        body.append(f'<rect x="{auc_left}" y="{y}" width="{auc_width * value:.1f}" height="22" rx="3" fill="{color}"/>')
        body.append(text(auc_left + auc_width * value + 12, y + 16, f"{value:.3f}", 13, color, "bold"))
    write_svg(
        "retrieval-feasibility.svg",
        "Singleton retrieval feasibility and AUROC",
        "Bars show source counts with explicit and varying denominators, followed by distinct AUROC targets for any true mate and safe unique destination.",
        width,
        height,
        "".join(body),
    )


def repair_chart():
    names = (
        ("Max-link", "singleton_maxlink_b20_s0"),
        ("Random 0", "singleton_random0_b20_s0"),
        ("Random 1", "singleton_random1_b20_s0"),
        ("Random 2", "singleton_random2_b20_s0"),
    )
    metrics = (
        ("ACC", "delta_acc", COLORS["blue"]),
        ("FP", "delta_fp", COLORS["teal"]),
        ("Pairwise F1", "delta_pairwise_f1", COLORS["amber"]),
    )
    width, height = 1100, 570
    left, top, chart_w, chart_h = 100, 130, 900, 260
    minimum, maximum = -0.7, 0.7
    zero_y = top + chart_h * maximum / (maximum - minimum)
    body = [text(48, 42, "Bounded singleton repair: metric and pair-error trade-offs", 23, COLORS["navy"], "bold")]
    body.append(text(48, 70, "Metric changes in percentage points; all runs use the same seed-0 baseline and 20 requests", 14, COLORS["gray"]))
    for tick in (-0.5, 0, 0.5):
        y = top + chart_h * (maximum - tick) / (maximum - minimum)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="{COLORS["navy"] if tick == 0 else COLORS["grid"]}" stroke-width="{2 if tick == 0 else 1}"/>')
        body.append(text(left - 12, y + 4, f"{tick:+.1f}", 12, COLORS["gray"], anchor="end"))
    body.append(text(35, top + chart_h / 2, "Delta (pp)", 13, COLORS["gray"]))
    loaded = []
    for label, folder in names:
        loaded.append((label, load_json(f"results/er_final/{folder}/metrics.json")))
    group_w = chart_w / len(names)
    bar_w, gap = 18, 5
    for i, (label, data) in enumerate(loaded):
        center = left + group_w * (i + 0.5)
        total_w = len(metrics) * bar_w + (len(metrics) - 1) * gap
        start_x = center - total_w / 2
        for j, (metric_label, key, color) in enumerate(metrics):
            value = data[key] * 100
            bar_h = abs(value) / (maximum - minimum) * chart_h
            x = start_x + j * (bar_w + gap)
            y = zero_y - bar_h if value >= 0 else zero_y
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="2" fill="{color}"/>')
            body.append(text(x + bar_w / 2, y - 5 if value >= 0 else y + bar_h + 15, f"{value:+.2f}", 10, color, "bold", "middle"))
        body.append(text(center, top + chart_h + 34, label, 14, COLORS["text"], "bold", "middle"))
        fm = data["delta_false_merge_pairs"]
        fs = -data["delta_false_split_pairs"]
        body.append(text(center, top + chart_h + 58, f"+{fm} false merges / {fs} false splits removed", 10, COLORS["gray"], anchor="middle"))
    legend_y = 500
    for i, (label, _, color) in enumerate(metrics):
        x = 340 + i * 145
        body.append(f'<rect x="{x}" y="{legend_y}" width="13" height="13" fill="{color}"/>')
        body.append(text(x + 20, legend_y + 12, label, 12))
    write_svg(
        "singleton-repair.svg",
        "Singleton repair metric changes and pairwise error trade-offs",
        "Diverging bars show changes in ACC, FP-measure and pairwise F1 in percentage points for four completed 20-request runs. Labels below show false merges added and false splits removed.",
        width,
        height,
        "".join(body),
    )


def main():
    validate_sources()
    comparison_chart()
    mdg_chart()
    retrieval_chart()
    repair_chart()
    for filename in (
        "seed0-ablation.svg",
        "mdg-audit.svg",
        "retrieval-feasibility.svg",
        "singleton-repair.svg",
    ):
        print(f"Wrote docs/figures/{filename}")


if __name__ == "__main__":
    main()
