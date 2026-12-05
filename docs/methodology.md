# Methodology

This page describes the implementation and saved evaluation artifacts in this checkout. It distinguishes the LLM-CER workflow from project-specific audits and repair extensions.

## Study target and data

The target is the full Cora citation dataset. The maintained data files are [`cora.csv`](../llmcer_modified/datasets/cora/cora.csv) and [`gt.csv`](../llmcer_modified/datasets/cora/gt.csv). Their SHA-256 digests match those recorded by the final-artifact manifests: respectively `4af9920cddb8ae00c2088b23e77ba154ec0d10e29356cbe22ef6b072dd4000aa` and `9ac0e1a7ebbbc73cd857c019b1a7e58caaa006ca22ff88e04ddf0f77199c7f8d`.

The validation artifact evaluates 1,295 records. Ground truth does not list 19 dataset IDs; the pipeline's reported evaluation extends them as singleton gold entities. A sensitivity calculation is saved for the 1,276 records covered by the ground truth. These are distinct evaluation populations and should not be combined.

The result manifests identify the LLM as `llama3.1-8k`; the experiment summary says `llama3.1-8k:latest`, model ID `9ac7e38d2827`. The request code sets an 8,192-token context option, temperature zero initially, up to three attempts, and a 1,024-token response cap. The local wrapper also uses a JSON prompt/parser, retries, singleton fallback, and an optional disk cache. These are adaptations, not identical reproduction conditions. The checked-in configuration defaults to `all-MiniLM-L6-v2` (or a local model directory if present), but the final manifests do not record an embedding-model version or digest. Do not treat the LLM model identifier as embedding provenance.

The experiment log reports `THRESHOLD_MODE=best`, block threshold 0.90, merge threshold 0.900, set-size limit 9, and diversity target 4. In the pipeline source, the seed initializes NumPy immediately before LSH blocking. It does not certify deterministic embeddings or deterministic model output.

## Pipeline

1. **Vectorize records.** The implementation combines row attributes, encodes the text with Sentence Transformers, and computes cosine similarities ([`vectorization.py`](../llmcer_modified/llmcer/vectorization.py)).
2. **Block.** LSH builds a graph from above-threshold similarities and returns connected components ([`clustering.py`](../llmcer_modified/llmcer/clustering.py)). Records in different blocks are not merged by the pipeline.
3. **Construct record sets.** Next Record Set (NRS) uses embedding clusters, a set-size limit and a diversity target, then orders selected records by similarity ([`record_set.py`](../llmcer_modified/llmcer/record_set.py)).
4. **Cluster with the LLM.** The wrapper requests JSON cluster assignments, cleans malformed/incomplete assignments and retries failures before singleton fallback ([`llm_interaction.py`](../llmcer_modified/llmcer/llm_interaction.py)).
5. **Apply the Misclustering Detection Guardrail.** For each non-singleton cluster member, the code compares the minimum similarity to its within-cluster peers with the maximum similarity to records in other clusters. A violation causes rejection and record-set regeneration; singleton clusters are skipped because they have no within-cluster peer ([`mdg_check`](../llmcer_modified/llmcer/clustering.py)).
6. **Merge hierarchically.** The Cluster Merge (CMR) code picks representative records, forms bounded sets that avoid putting two clusters from the same source set together, re-clusters representatives, and unions the corresponding original clusters ([`cluster_merge.py`](../llmcer_modified/llmcer/cluster_merge.py)).
7. **Evaluate.** The final partition is compared to ground truth; missing GT IDs are treated as singleton gold clusters in the main pipeline.

## Metrics

- **ACC:** construct a predicted-cluster by gold-cluster contingency matrix, find the maximum one-to-one assignment with the Hungarian algorithm, and divide matched records by the evaluation population.
- **Purity:** for each predicted cluster, count its largest gold-label intersection; sum these maxima and divide by the number of records.
- **Inverse purity:** for each gold entity, count its largest predicted-cluster intersection; sum and divide by the number of records.
- **FP-measure:** the code's default `beta=1` harmonic mean of purity and inverse purity. It is not pairwise F1.
- **Pairwise F1:** consider record pairs. A pair is positive if its two records are together; precision and recall use predicted-positive and gold-positive pairs, respectively. Their harmonic mean is pairwise F1.
- **False-merge pairs:** predicted-together pairs that are not together in the gold partition. **False-split pairs:** gold-together pairs separated by the prediction.

Definitions follow [`metrics.py`](../llmcer_modified/llmcer/metrics.py) and the independent offline scorer in [`er_final.py`](../experiments/er_final.py). The seed-0 full-population metrics and GT-covered-only sensitivity are in [`metric_validation.json`](../results/er_final/validate_seed0/metric_validation.json).

One reassignment can affect many pairs: in a synthetic example, moving a record into a target cluster containing several records from other gold entities creates one false-merge pair per nonmatching target member. This is why a request-level “helpful” decision can still worsen aggregate pairwise or cluster metrics.

## Audit and extension protocols

### MDG audit

[`audit_mdg.py`](../audit/audit_mdg.py) wraps the production guardrail, records each evaluated record-set clustering and classifies it against the ground truth. A clustering is “wrong” if any pairwise same/different decision within that set disagrees with gold. A repeated/regenerated record set may contribute multiple decisions; counts are not counts of unique entities or final clusters.

For an accepted erroneous decision, categories are:

- `over_merge_exempt`: fewer than two nonempty clusters, so the guardrail exits without a comparison;
- `singleton_exempt`: a singleton has a true match elsewhere in the record set and singleton checking is skipped;
- `heuristic_miss`: the remaining cases where the similarity rule did not reject.

These are operational categories defined by the audit code; they do not prove causal responsibility for every error assigned to a category.

### Retrieval and bounded singleton repair

[`er_final.py`](../experiments/er_final.py) operates on a frozen baseline partition. It ranks singleton sources by their maximum cosine similarity to non-singleton clusters, proposes the top two destinations, and selects representatives for each destination. In repair mode, the model chooses A, B, or KEEP; an A/B decision moves the singleton into the selected cluster. Ranking and prompts do not use gold labels; gold labels are used by the offline evaluation and per-move diagnostics. The final artifacts report moves, requests, errors and metric changes.

The retrieval analysis separates having any true mate, being eligible for a target, finding a candidate among the top two, finding it among representatives, and identifying a safe unique destination. Those outcomes have nested but non-identical denominators. AUROC for “any true mate” must not be presented as safe-destination AUROC.

### Other repair and oracle analyses

The earlier `repair_proto.py` study asks the model to split selected existing clusters, then assigns other members by representative similarity. Its `k` values are the number of candidate clusters selected, **not** a fixed number of LLM requests. The headroom experiments use ground truth to select oracle moves/splits and therefore are ceilings, not deployable repair methods. They must not be compared as matched-budget outcomes to the later bounded singleton verifier.

## Reproduction fidelity

Prompt format, model wrapper, timeout/retry behavior, cache, blocking seed, and the local model differ from an unmodified paper setup. Result files do not pin the embedding artifact or exact upstream Git commit. Consequently, this repository reports local outcomes and avoids a direct numerical claim of paper equivalence or attribution of observed differences to the LLM alone.
