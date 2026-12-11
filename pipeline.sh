#!/bin/zsh
# Sequential pipeline: one model on the GPU at a time, lowest priority.
set -u
cd "$(dirname "$0")"
. .venv/bin/activate
export HF_HOME=$PWD/hfcache
log() { echo "[$(date +%H:%M:%S)] $*"; }
while pgrep -f "run_eval.py --model models/Orkhon" >/dev/null; do sleep 30; done
log STAGE bilge_eval_finished
uv cache clean >/dev/null 2>&1
log STAGE convert_qwen_start "$(df -h . | tail -1 | awk '{print $4}') free"
nice -n 19 python -m mlx_lm convert --hf-path mlx-community/Qwen3-8B-Base-bf16 --mlx-path models/Qwen3-8B-Base-4bit -q --q-bits 4 --q-group-size 64 > logs/convert_qwen2.log 2>&1 || { log STAGE convert_qwen_FAILED; tail -3 logs/convert_qwen2.log; exit 1; }
python -c "import shutil; shutil.rmtree('hfcache/hub/models--mlx-community--Qwen3-8B-Base-bf16', ignore_errors=True)"
log STAGE convert_qwen_done "$(du -sh models/Qwen3-8B-Base-4bit | cut -f1)" "$(df -h . | tail -1 | awk '{print $4}') free"
nice -n 19 python src/run_eval.py --model models/Qwen3-8B-Base-4bit --tasks all --out "results/Qwen3-8B-Base (4-bit)" > logs/run_qwen.log 2>&1 || { log STAGE qwen_eval_FAILED; grep -E -A3 "Traceback|Error" logs/run_qwen.log | tail -8; exit 1; }
log STAGE qwen_eval_done
nice -n 19 python src/run_eval.py --model models/Meta-Llama-3.1-8B-4bit --tasks all --out "results/Llama-3.1-8B (4-bit)" > logs/run_llama.log 2>&1 || { log STAGE llama_eval_FAILED; grep -E -A3 "Traceback|Error" logs/run_llama.log | tail -8; exit 1; }
log STAGE llama_eval_done
log STAGE gemma_skipped_memory_limit
python src/analyze.py results "Bilge-9B-base (4-bit)" > logs/analyze.log 2>&1
log STAGE ALL_DONE
