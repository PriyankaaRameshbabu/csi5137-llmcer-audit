# Reproducibility and inspection

The committed outputs are the primary review path. Do not run Ollama, regenerate embeddings, replay inference, or overwrite result files as part of submission review.

## Route 1 — inspect saved evidence (recommended)

No Python dependencies or model service are needed to read the documentation and committed JSON, logs, manifests, partitions and SVG figures. Begin with [the results](docs/results.md) and [artifact index](ARTIFACT_INDEX.md). The static plots can be regenerated from the JSON with the standard library only:

```bash
python docs/figures/generate_figures.py
```

The generator reads saved JSON under `results/`, validates key run identities and writes only SVG files under `docs/figures/`. It does not import scientific code, call Ollama, access a cache or write to the results directory.

## Route 2 — optional offline metric verification

[`experiments/er_final.py`](experiments/er_final.py) has a `validate` mode that reads a saved partition, the Cora dataset and ground truth, then calculates metrics without making LLM requests or generating embeddings. This was not run for this documentation task.

If a team member chooses to use it, do so in a disposable copy with dependencies available and the ignored `upstream-llmcer/` working directory populated with the exact source layout required by the script. Supply a **new output directory outside `results/`**; the script refuses an existing output directory and writes a manifest plus metrics there. Example:

```bash
python experiments/er_final.py --mode validate \
  --partition results/B0_cora_seed0.txt \
  --out /tmp/llmcer-validation-review
```

This command is not needed to inspect the submitted results. On Windows, use an equivalent new temporary directory path. Do not point `--out` at a committed result directory. The script's embedded default import path is `upstream-llmcer`; the maintained `llmcer_modified/` tree is a reference copy and should not be silently substituted without review.

## Route 3 — historical fresh-run recipe (optional for future readers)

Fresh inference is outside the review requirement and must not run in this submission checkout. Historical setup is documented here only for a reader who intentionally reproduces later in a separate disposable clone.

The project notes describe macOS/Apple Silicon, Conda Python 3.10, Ollama, and `llama3.1-8k`. The committed [`requirements-lock.txt`](requirements-lock.txt) is a snapshot, but includes a machine/build-specific `file://` dependency entry and is not a portable lock for Windows or every platform. The recorded upstream working clone is ignored and not present in this checkout; its exact Git commit is not recorded in the final manifests. A current upstream HEAD must not be mistaken for the historical source revision.

Historical setup in a separate copy:

```bash
git clone https://github.com/ZJU-DAILY/LLMCER.git upstream-llmcer
cd upstream-llmcer
git apply ../patches/mac-ollama-fixes.patch
cd ..
conda create -n llmcer python=3.10 -y
conda activate llmcer
pip install -r upstream-llmcer/requirements.txt
```

Apply the patch once, or use the maintained copy as a reference after verifying its contents; do not apply the patch a second time to already modified source. The root [`env.sh`](env.sh) contains a machine-specific directory and assumes a Conda environment. It is historical and has not been made portable or changed. A reader should replace those local paths in their own shell and set the variables manually, for example:

```bash
UP="$PWD/upstream-llmcer"
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_API_KEY=ollama
export OPENAI_MODEL=llama3.1-8k
export DATASET_PATH="$UP/datasets/cora/cora.csv"
export GROUND_TRUTH_PATH="$UP/datasets/cora/gt.csv"
export THRESHOLD_MODE=best
export SEED=0
export LLM_CACHE="$PWD/logs/llm_cache_8k.jsonl"
```

The historical `audit/audit_mdg.py` command runs the full LLM pipeline and writes fixed result/log paths. It is **not** an offline check:

```bash
python -u audit/audit_mdg.py
```

Only run it in a separate disposable checkout with a separate cache and result directory arrangement. Never run it in this submission checkout or copy regenerated outputs over the archived evidence. The final manifest identifies `llama3.1-8k`; the summary additionally gives tag `llama3.1-8k:latest` and model ID `9ac7e38d2827`. Model tags can move, local decoding may vary, and cache hits preserve outputs from earlier requests; cache replay does not demonstrate bitwise reproducibility or mean every counted call was a physical request.

## Provenance to retain

- The final saved bundle's Cora and ground-truth digests match the maintained data files. The baseline partition digest matches after LF newline normalization; on this Windows checkout the file is CRLF because `core.autocrlf` is enabled.
- The no-MDG validation manifest names `results/er_final/no_mdg_seed0/final_results.txt`, but that partition is absent. Its saved scores are documented as evidence, not re-created here.
- Embedding model revision, upstream commit, runtime Ollama context telemetry, hardware specification and complete environment provenance are not all captured in the final run manifests.
- Some existing manifests/logs contain machine-specific absolute paths. Review those files before redistribution; do not silently rewrite experimental evidence.

No inference or embedding regeneration has been performed for this documentation work.
