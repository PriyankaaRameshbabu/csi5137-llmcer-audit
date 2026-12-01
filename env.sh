cd ~/Desktop/csi5137-llmcer-reproduction
conda activate llmcer
export UP="$PWD/upstream-llmcer"
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_API_KEY=ollama
export OPENAI_MODEL=llama3.1-8k
export DATASET_PATH="$UP/datasets/cora/cora.csv"
export GROUND_TRUTH_PATH="$UP/datasets/cora/gt.csv"
export THRESHOLD_MODE=best
export SEED=${SEED:-0}
export LLM_CACHE="$PWD/logs/llm_cache_8k.jsonl"
echo "SEED=$SEED  MODEL=$OPENAI_MODEL  cache lines: $(wc -l < $LLM_CACHE)"
