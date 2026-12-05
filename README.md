# Reproducing LLM-CER: Guardrail Effectiveness and Selective Repair in Entity Resolution

**CSI5137 · Advanced Topics in Data Management · Project 2 · Fall 2026**
School of Electrical Engineering and Computer Science, University of Ottawa

## Project team

| Team member | Affiliation | Student number |
|---|---|---:|
| Vineela Pulagam | School of Electrical Engineering and Computer Science, University of Ottawa | 300493522 |
| Priyanka Rameshbabu | School of Electrical Engineering and Computer Science, University of Ottawa | 300506480 |
| Nidhi Jani | School of Electrical Engineering and Computer Science, University of Ottawa | 300518170 |

This repository records an adapted reproduction of [LLM-CER](https://arxiv.org/abs/2506.02509) on the Cora citation dataset, followed by an audit of its Misclustering Detection Guardrail (MDG) and exploratory selective-repair studies. The released implementation is adapted to use a local Llama 3.1 8B model through Ollama. This is a reproduction and critical assessment, not a model benchmark.

The course report is submitted separately; this repository is its auditable companion.

**Assessment:** the end-to-end Cora workflow ran and its saved seed-0 metrics were independently checked in a saved validation artifact. Numerical agreement with the paper is partial and the guardrail and repair results are exploratory. Important negative outcomes and missing provenance are documented rather than hidden.

> **Final experiment artifacts:** [`results/er_final/`](results/er_final/) · [Full results](docs/results.md) · [Artifact index](ARTIFACT_INDEX.md)

## Results at a glance

| Experiment | ACC | FP-measure | Scope |
|---|---:|---:|---|
| [Local baseline](results/er_final/validate_seed0/metric_validation.json) | 0.79537 | 0.89149 | Seed 0; independent metric-validation artifact |
| [No-MDG ablation](results/er_final/no_mdg_seed0/independent_validation/metric_validation.json) | 0.80618 | 0.89799 | Seed 0 only; saved validation artifact |
| [Max-link singleton repair](results/er_final/singleton_maxlink_b20_s0/metrics.json) | 0.79846 | 0.89059 | Seed-0 baseline; 20 verifier requests |

The no-MDG run is higher on these seed-0 scores, but this single ablation does not establish a general MDG effect. Max-link repair raises ACC slightly while lowering FP-measure. The three random singleton-repair draws vary in direction. Read the denominators, run identities, caveats, and underlying source files in [the results discussion](docs/results.md).

### Start here

- [Results and critical analysis](docs/results.md)
- [Methodology and metric definitions](docs/methodology.md)
- [Offline inspection and optional reproduction routes](REPRODUCIBILITY.md)
- [Claim-to-evidence artifact index](ARTIFACT_INDEX.md)
- [AI-use disclosure](AI_USAGE.md)

## Research questions

| Question | Scope | Current assessment |
|---|---|---|
| RQ1 — Reproduction | Full Cora pipeline; three blocking seeds; independent seed-0 metric validation | Operationally successful; numerical agreement remains partial |
| RQ2 — Guardrail | Decision-level audit and one seed-0 no-MDG ablation | Audit exposes structural miss categories; observed ablation is not a multi-seed causal result |
| RQ3 — Selective repair | Retrieval diagnostics, oracle analyses, cluster splitting, and bounded singleton re-attachment | Limited and mixed results; detecting a likely mate is easier than choosing a safe destination |

## Workflow

```mermaid
flowchart LR
    A[Cora records] --> B[Sentence embeddings and LSH blocking]
    B --> C[Record-set construction]
    C --> D[LLM in-context clustering]
    D --> E[MDG check and regeneration]
    E --> F[Hierarchical merging within blocks]
    F --> G[Final partition and metrics]
    E -.-> H[Decision-level MDG audit]
    G -.-> I[Retrieval and repair studies]
    I --> J[Offline metric evaluation]
```

The diagram summarizes the implementation and evaluation work; it is not a reproduced figure from the paper. All charts in this repository are generated from saved experiment JSON. See [the workflow notes](docs/methodology.md) and [the chart sources](docs/figures/generate_figures.py).

## Repository map

| Path | Purpose |
|---|---|
| [`llmcer_modified/`](llmcer_modified/) | Maintained reference copy, Cora data files, and upstream MIT license |
| [`patches/mac-ollama-fixes.patch`](patches/mac-ollama-fixes.patch) | Local changes against the upstream layout |
| [`audit/`](audit/) | MDG audit, offline analysis, and repair prototypes |
| [`experiments/er_final.py`](experiments/er_final.py) | Offline validation/retrieval modes and the bounded singleton-repair experiment code |
| [`results/`](results/) | Saved partitions and JSON evidence, including the final artifact bundle |
| [`logs/`](logs/) | Historical execution and summary logs |
| [`docs/`](docs/) | Methodology, results, charts, and disclosure |

## Reproducibility and limitations

The final bundle identifies `llama3.1-8k` (the experiment summary records `llama3.1-8k:latest` and a model ID), the Cora and ground-truth digests, and a baseline-partition digest. The current checked-in baseline partition matches the recorded digest after normalizing Windows line endings to LF. The saved no-MDG validation names a partition that is not present in the checkout, and the result manifests do not pin the embedding-model artifact or upstream source commit. These gaps are documented in the [artifact index](ARTIFACT_INDEX.md) and [reproducibility notes](REPRODUCIBILITY.md).

The work covers one dataset and one local LLM configuration; the ablation is seed 0, and the bounded random comparison has three draws. This repository reports local measurements and does not claim to reproduce an original plotted paper figure or provide a direct paper-table comparison. The full planned SUCR ablation was not completed. See [threats to validity](docs/results.md#threats-to-validity-and-scope).

## Attribution and use

This project adapts the [ZJU-DAILY LLM-CER implementation](https://github.com/ZJU-DAILY/LLMCER); its included [MIT license](llmcer_modified/LICENSE) remains applicable to that code. Local prompt, request-handling, cache, seed, and audit changes are project adaptations, not claims by the original authors. Experimental model use and assistance in preparing this repository are disclosed in [AI_USAGE.md](AI_USAGE.md).
