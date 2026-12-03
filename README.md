# CSI5137 Project 2: Auditing LLM-CER's Misclustering Guardrail on Cora

Reproduction of [LLM-CER](https://github.com/ZJU-DAILY/LLMCER) on Cora with a local model (llama3.1:8b via Ollama),
an audit of its Misclustering Detection Guardrail (MDG), and tests of structural-risk-guided repair (SUCR).

**Headline results (Cora, seeded baseline, 3 seeds):** ACC 0.7964 (0.7938 to 0.8000), FP-measure 0.8915 (0.8906 to 0.8923).
The MDG accepted 282 of 465 record-set clusterings and 135 of those (47.9%) contained a real error, 94% of them in the two
cases the MDG cannot check. Repairing clusters with llama3.1:8b gave no gain above noise except a small effect for
size-ranked verification of the largest clusters (about +0.0095 ACC, +0.0048 FP at 5 to 10 repairs).
Full write-up: see the results report. Every number traces to a file in `logs/` or `results/`.

## Repository layout

| Path | What it is |
|---|---|
| `llmcer_modified/` | Reference copy of the authors' LLM-CER code (MIT License, see its `LICENSE`) with our changes to four files: `llmcer/config.py`, `llmcer/llm_interaction.py`, `llmcer/pipeline.py`, `scripts/run_pipeline.py`. The authors' paper PDF is not included |
| `upstream-llmcer/` | Local working clone of the authors' code with the same changes (git-ignored; created in setup) |
| `patches/mac-ollama-fixes.patch` | Exact diff of our changes against the cloned upstream code |
| `report/` | Results report (PDF) |
| `audit/audit_mdg.py` | RQ2 audit; also runs the full baseline pipeline |
| `audit/risk_offline.py` | Offline test of structural risk signals (no LLM calls) |
| `audit/headroom.py` | Oracle headroom on the final clustering |
| `audit/final_detect.py` | Final-level detection and budgeted oracle curves |
| `audit/repair_proto.py` | Real-LLM repair prototype (size / cohesion / random rankings) |
| `audit/summarize_seeds.py` | Pools the three seeds into one table |
| `env.sh` | Sets every environment variable; source it in every new terminal |
| `logs/` | Console logs, plus `llm_cache_8k.jsonl` (cache of LLM replies) |
| `results/` | JSON results and final clusters per seed |
| `requirements-lock.txt` | Frozen Python packages |

## One-time setup (macOS, Apple silicon)

```bash
# tools
brew install ollama git
brew install --cask miniforge          # then: conda init zsh, and restart the terminal

# environment
git clone https://github.com/ZJU-DAILY/LLMCER.git upstream-llmcer      # skip if already present
cd upstream-llmcer && git apply ../patches/mac-ollama-fixes.patch && cd ..
# alternative to the clone + patch: cp -r llmcer_modified upstream-llmcer
conda create -n llmcer python=3.10 -y && conda activate llmcer
pip install -r upstream-llmcer/requirements.txt

# model: use the app or the brew service, NOT a second `ollama serve`
brew services start ollama
ollama pull llama3.1:8b
cat > /tmp/Modelfile <<'EOF'
FROM llama3.1:8b
PARAMETER num_ctx 8192
EOF
ollama create llama3.1-8k -f /tmp/Modelfile
```

Why the 8k variant: Ollama's OpenAI-compatible endpoint ignored the `num_ctx` request option in our runs
(`ollama ps` showed a 4096 context), so the larger context is baked into the model.

## Every session

```bash
cd ~/Desktop/csi5137-llmcer-reproduction      # adjust to where the repo lives
source env.sh                                 # activates conda, exports all variables
curl -s http://localhost:11434/v1/models | head -c 100     # JSON means Ollama is up
ollama list | grep llama3.1-8k                              # the model must exist
```

`env.sh` sets `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL=llama3.1-8k`, `DATASET_PATH`, `GROUND_TRUTH_PATH`,
`THRESHOLD_MODE=best`, `SEED` (default 0) and `LLM_CACHE=logs/llm_cache_8k.jsonl`.
Exports are lost in every new terminal window, so always source it first.

## Run order

Run from the repo root after `source env.sh`. Use `caffeinate -i` for long runs and keep the laptop plugged in.

```bash
# 1. Baseline B0 + MDG audit (RQ1 + RQ2). A fresh run takes roughly 25 to 60 minutes of LLM time.
caffeinate -i python -u audit/audit_mdg.py 2>&1 | tee logs/audit_cora.log
cp final_results.txt results/B0_cora_seed0.txt        # NOTE: this file holds final CLUSTERS, not metrics

# 2. Offline risk signals (no LLM calls, about a minute)
python audit/risk_offline.py 2>&1 | tee logs/risk_offline_v2.log

# 3. Oracle headroom, then final-level detection (replay from cache, minutes)
python audit/headroom.py 2>&1 | tee logs/headroom.log
python audit/final_detect.py 2>&1 | tee logs/final_detect.log

# 4. Real-LLM repair prototype, seed 0 (new prompts, roughly 10 to 30 minutes)
caffeinate -i python -u audit/repair_proto.py 2>&1 | tee logs/repair_proto_v2.log
cp results/repair_proto_cora.json results/repair_proto_seed0.json

# 5. Seeds 1 and 2 (each re-runs the baseline with new blocks, then the prototype)
for s in 1 2; do
  export SEED=$s; source env.sh
  caffeinate -i python -u audit/repair_proto.py 2>&1 | tee logs/repair_proto_seed$s.log
  cp results/repair_proto_cora.json results/repair_proto_seed$s.json
  cp final_results.txt results/B0_seed$s.txt
done

# 6. Pooled summary
python audit/summarize_seeds.py 2>&1 | tee logs/summary_seeds.log
```

**Expected check:** with `SEED=0` and a warm cache, the baseline reproduces ACC 0.7954 and FP-measure 0.8915.
The numbers can differ on a cold cache, because Ollama decoding is not bit-for-bit deterministic.

**Reading results:** the pipeline prints a `FINAL METRICS REPORT`. `final_results.txt` only stores the final clusters.
Metrics are in the logs, and each `repair_proto_seed*.json` carries its seed's baseline ACC and FP.

## What was changed from the released code

- Classification prompt rewritten to return a JSON object with a `clusters` key, JSON response mode, and a Cora-specific
  system prompt (done during the smoke test).
- Call wrapper: up to 3 attempts, singleton fallback, 240 s timeout (`LLM_TIMEOUT`), 1024-token reply cap
  (`LLM_MAX_TOKENS`), tolerant parser, restored API-call and token accounting.
- Disk cache of successful replies (`LLM_CACHE`); failed or unparseable replies are never cached.
- `numpy` seeded before LSH blocking (`SEED`), one worker thread.

See `patches/mac-ollama-fixes.patch` for the exact diff.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Script runs the wrong dataset (`demo_dataset`) or a `~/upstream-llmcer` path appears | Wrong copy or missing variables. Run `source env.sh` and check the log says `Ground truth loaded, 93 clusters.` |
| `404 model not found` | `ollama list`. Re-create `llama3.1-8k` (see setup) and check `OPENAI_MODEL` |
| Run looks stalled | Check that `logs/llm_cache_8k.jsonl` keeps growing (`wc -l`). If it does not for 15+ minutes, run `ollama ps`, restart Ollama (`brew services restart ollama`), press Ctrl+C and re-run the same command; the cache resumes |
| Many `FALLBACK` or `bad/empty JSON` lines | The model is overloaded or the Mac is hot. Pause, close other apps, re-run |
| Baseline no longer reproduces | Check `SEED`, `LLM_CACHE`, and `git -C upstream-llmcer status`. Changing the prompt or model changes the cache keys |
| `matmul` RuntimeWarnings | Harmless. The similarity matrix was checked: no NaN values, range 0.002 to 1.0 |

## Backups

`logs/llm_cache_8k.jsonl` is the most valuable file: it makes every result re-runnable in seconds. Keep a copy
outside the repo (for example `cp logs/llm_cache_8k.jsonl ~/Desktop/llm_cache_backup.jsonl`) and tag releases
with `git tag v1-final`.

## Limitations

One dataset, one 8B model, seeds that change only the LSH blocking, audit errors measured on record sets rather than
final clusters, and an unexplained FP-measure gap to the paper (paper: ACC 0.90, FP 0.71 on Cora; ours: 0.7964, 0.8915).
The full SUCR modules and the B0 to B4 ablation from the original plan were not built; see the report, Section 10.
