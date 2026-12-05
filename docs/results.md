# Results and interpretation

All local experimental values below are read from saved files in the repository. Charts are generated offline from those JSON artifacts; no inference is needed to inspect them. This page reports local experimental measurements and does not claim a direct numerical reproduction of the paper's tables.

## RQ1 — Cora reproduction

The baseline seed summary reports the following values from the three blocking seeds:

| Blocking seed | ACC | FP-measure | Reported API-call count |
|---:|---:|---:|---:|
| [0](../results/repair_proto_seed0.json) | 0.7954 | 0.8915 | 468 |
| [1](../results/repair_proto_seed1.json) | 0.8000 | 0.8923 | 470 |
| [2](../results/repair_proto_seed2.json) | 0.7938 | 0.8906 | 465 |
| [Mean](../logs/summary_seeds.log) | 0.7964 | 0.8915 | 467.7 |

Source: [`summary_seeds.log`](../logs/summary_seeds.log); the per-seed metric JSONs are [`seed 0`](../results/repair_proto_seed0.json), [`seed 1`](../results/repair_proto_seed1.json), and [`seed 2`](../results/repair_proto_seed2.json). The call counts are pipeline-reported attempts, not verified physical network requests. Cache hits, retries and failure handling make “API calls” an unsafe synonym for remote requests.

The saved seed-0 validation reports ACC **0.7953668**, purity **0.8872587**, inverse purity **0.8957529**, FP-measure **0.8914856**, and pairwise F1 **0.7962296** over **1,295** records. Its GT-covered-only sensitivity reports ACC 0.7985893 and FP-measure 0.8934162 over 1,276 records; 19 IDs are absent from the ground-truth file and are treated as singleton gold entities in full evaluation. See [`metric_validation.json`](../results/er_final/validate_seed0/metric_validation.json) and its [`manifest.json`](../results/er_final/validate_seed0/manifest.json).

**Verdict:** the local pipeline completed and saved metrics were independently recomputed by the project validation artifact. This is operational reproduction success, not full numerical reproduction. Numerical differences cannot be attributed to the LLM alone: the implementation, prompts, model, environment and possibly embedding model differ. Direct paper-table comparison is outside the claims made here.

## RQ2 — MDG audit and ablation

### Decision-level audit

The audited run contains **465** record-set decisions. Of these, **282** were accepted and **183** rejected. Among accepted decisions, **147** were clean and **135** contained an error (**47.87%**). Among rejected decisions, **169** were true positives and **14** false alarms. The saved audit categories classify 53 accepted errors as over-merge exemptions, 74 as singleton exemptions and 8 as heuristic misses. Thus 127/135 (**94.07%**) fall in the first two structural categories.

Derived from the saved counts: detection precision = 169/183 (**92.35%**); recall = 169/304 (**55.59%**); and 135/304 (**44.41%**) of erroneous decisions were accepted. Source: [`audit_cora.json`](../results/audit_cora.json), with the detailed record-set snapshots in [`audit_cora_log.jsonl`](../results/audit_cora_log.jsonl) and the execution context in [`audit_cora.log`](../logs/audit_cora.log).

<figure>
<img src="figures/mdg-audit.svg" alt="Counts of clean and erroneous accepted decisions, false alarms and detected errors, followed by the three types of accepted error.">
<figcaption>MDG decision counts and accepted-error categories. The first panel uses all 465 decisions; the second uses only the 135 accepted erroneous decisions. This is a decision-level audit, including regeneration attempts, not a count of unique records or final clusters.</figcaption>
</figure>

The record-set audit is regeneration-dependent: repeated snapshots may represent the same original record set. Categories are explanatory labels produced by the audit code, not causal proof for individual errors.

### Seed-0 no-MDG ablation

| Metric | [MDG run](../results/er_final/validate_seed0/metric_validation.json) | [No-MDG run](../results/er_final/no_mdg_seed0/independent_validation/metric_validation.json) | Difference (OFF − ON) |
|---|---:|---:|---:|
| ACC | 0.7953668 | 0.8061776 | +0.0108108 |
| FP-measure | 0.8914856 | 0.8979892 | +0.0065036 |
| Pairwise F1 | 0.7962296 | 0.8017043 | +0.0054747 |
| False-merge pairs | 4,207 | 4,190 | −17 |
| False-split pairs | 3,035 | 2,884 | −151 |
| Final clusters | 150 | 147 | — |

The no-MDG metric artifact reports **363** API calls versus **468** in the seed-0 MDG log, a 22.44% reduction in reported calls. These counts describe the code's accounting, not necessarily physical requests. No-MDG reports zero MDG interventions. Sources: [`experiment_summary.json`](../results/er_final/experiment_summary.json), [`no-MDG execution log`](../results/er_final/no_mdg_seed0/execution.log), and [`no-MDG metric validation`](../results/er_final/no_mdg_seed0/independent_validation/metric_validation.json).

<figure>
<img src="figures/seed0-ablation.svg" alt="Grouped bars compare baseline and no-MDG seed-0 ACC, FP-measure and pairwise F1 on a zero-to-one scale.">
<figcaption>Seed-0 scores, both evaluated on 1,295 records. The no-MDG partition file named by its validation manifest is absent from this checkout; its saved metrics are reported as recorded, but cannot currently be independently re-scored from that partition.</figcaption>
</figure>

**Verdict:** the observed seed-0 ablation is higher on all three reported clustering metrics. With one seed and a locally adapted configuration, this is a descriptive result, not a generalized causal estimate or a direct comparison with the paper.

## RQ3 — Retrieval and selective repair

### Retrieval feasibility

For 52 singleton sources, 42 have a true mate; 40 of those have an eligible non-singleton destination. The top-two candidate clusters contain a true mate for 35/40 eligible sources (**87.5%**), and their representatives contain one for 34/40 (**85.0%**). Only 20/52 sources (**38.46%**) have a safe unique target under the experiment's strict rule (20/42, **47.62%**, among sources with true mates).

The maximum-similarity ranking's AUROC is **0.9071** for detecting any true mate, but **0.6391** for identifying a safe unique target. These predict different outcomes and use different labels. Source: [`retrieval.json`](../results/er_final/retrieval_seed0/retrieval.json), with [`similarity_diagnostics.json`](../results/er_final/retrieval_seed0/similarity_diagnostics.json) and [`manifest.json`](../results/er_final/retrieval_seed0/manifest.json).

<figure>
<img src="figures/retrieval-feasibility.svg" alt="Horizontal bars show nested retrieval counts with their denominators; separate AUROC bars distinguish true-mate detection from safe-destination identification.">
<figcaption>Retrieval evidence. Each count is labeled with its actual denominator; the AUROC panel distinguishes “any true mate” from “safe unique target.” Similarity diagnostics report a 1,295 × 384 embedding array and 1,295 × 1,295 similarity matrix with zero non-finite similarities, alongside numerical warnings that should not be dismissed without context.</figcaption>
</figure>

### Bounded singleton repair

All four completed runs use the same frozen seed-0 baseline partition digest, model label and 20-request budget; their manifests distinguish max-link from three random-selection seeds. Values below are metric changes in percentage points (pp), relative to that baseline. Pair counts are changes in erroneous pairs.

| Selection | ΔACC (pp) | ΔFP (pp) | ΔPairwise F1 (pp) | False merges added | False splits removed |
|---|---:|---:|---:|---:|---:|
| [Max-link](../results/er_final/singleton_maxlink_b20_s0/metrics.json) | +0.309 | −0.089 | +0.065 | 276 | 202 |
| [Random draw 0](../results/er_final/singleton_random0_b20_s0/metrics.json) | +0.386 | −0.087 | +0.250 | 128 | 159 |
| [Random draw 1](../results/er_final/singleton_random1_b20_s0/metrics.json) | −0.386 | −0.515 | −0.607 | 348 | 49 |
| [Random draw 2](../results/er_final/singleton_random2_b20_s0/metrics.json) | −0.077 | −0.323 | −0.190 | 267 | 120 |

Sources: [`max-link metrics`](../results/er_final/singleton_maxlink_b20_s0/metrics.json), [`random draw 0`](../results/er_final/singleton_random0_b20_s0/metrics.json), [`random draw 1`](../results/er_final/singleton_random1_b20_s0/metrics.json), and [`random draw 2`](../results/er_final/singleton_random2_b20_s0/metrics.json). Each run's manifest, status, candidate schedule and per-request events are linked from the [artifact index](../ARTIFACT_INDEX.md).

<figure>
<img src="figures/singleton-repair.svg" alt="Diverging bars compare percentage-point changes in ACC, FP-measure and pairwise F1 for max-link and three random draws; a lower panel lists false-merge additions and false-split removals.">
<figcaption>Twenty-request singleton repair trade-offs. Positive pairwise metric changes do not imply that all pair errors improve: each run also adds false merges while removing false splits. Random draw 0 exceeds max-link on all three reported metric changes, but three random draws do not support significance or confidence claims.</figcaption>
</figure>

The max-link run makes 20 moves with no abstentions or invalid outputs; ten moves help and ten harm pairwise F1 when scored individually. It adds 276 false-merge pairs while removing 202 false-split pairs, a net increase of 74 erroneous pairs. Random draw 0 performs better on the three reported aggregate deltas; the other two draws are worse. This small, fixed baseline comparison is not evidence that random ranking generally dominates max-link.

### Earlier splitting and oracle studies

The earlier three-seed cluster-splitting prototype has a different intervention and cost unit. In the saved summary, size-ranked splitting at `k=5` yields mean ΔACC +0.0095 and ΔFP +0.0048; at `k=10`, the rounded means are also +0.0095 and +0.0048. At `k=20`, they are −0.0010 and −0.0006. Here `k` is selected clusters, not an inference-request budget. The summary and underlying results are [`summary_seeds.log`](../logs/summary_seeds.log) and the three per-seed prototype JSONs linked above. Older buggy prototype evidence remains archived at [`repair_proto_v1_buggy.json`](../results/old/repair_proto_v1_buggy.json) and is excluded from current claims.

The seed-0 oracle headroom artifact reports ΔACC +0.0278 for singleton reattachment, +0.1004 for splitting all impure clusters, and +0.1351 for both. These label-informed interventions are not deployable and are not matched-budget comparisons to the bounded verifier. Source: [`headroom_cora.json`](../results/headroom_cora.json).

**Verdict:** retrieval ranks candidates usefully for broad mate detection but does not reliably identify a safe destination. Bounded repair trades false splits for false merges and yields mixed aggregate effects. The full original SUCR ablation was not completed.

## Threats to validity and scope

| Limitation | Consequence for interpretation |
|---|---|
| One dataset and one local LLM configuration | No claim of model- or dataset-general performance |
| Prompt, wrapper, retries, cache, blocking and local model differ from the paper setup | Paper/local score differences cannot be attributed to the LLM alone |
| No direct paper-table comparison is reported | Local scores should not be interpreted as exact numerical agreement with the paper |
| Only one no-MDG ablation seed | No multi-seed estimate of the guardrail effect |
| Three random repair draws | Descriptive comparison only; no significance or confidence claims |
| Missing no-MDG partition file | Saved no-MDG metrics cannot be re-scored from the named partition here |
| Final manifests omit embedding artifact identity and upstream source commit | Full computational provenance is incomplete |
| Some existing manifests and logs contain environment-specific path strings; event logs include prompts and record text | These files carry release and privacy considerations beyond the summarized metrics |
| Planned full SUCR ablation was not completed | Repair findings are prototypes, not a completed reproduction of that study |
