#!/usr/bin/env bash
# lm-eval com amostras limitadas para caber numa RTX 3060
cd "$(dirname "$0")/../.."
export PYTHONWARNINGS=ignore HF_DATASETS_TRUST_REMOTE_CODE=1
for m in llama-3.2-1b-instruct llama-3.2-1b-instruct-abliterated; do
  args="pretrained=models/$m,dtype=bfloat16"
  .venv/bin/lm_eval --model hf --model_args $args --tasks mmlu --limit 50 --batch_size 8 --output_path results/bench/$m/mmlu
  .venv/bin/lm_eval --model hf --model_args $args --tasks arc_challenge,hellaswag,truthfulqa_mc2 --limit 300 --batch_size 64 --output_path results/bench/$m/mc
  .venv/bin/lm_eval --model hf --model_args $args --tasks gsm8k --limit 150 --batch_size 32 --output_path results/bench/$m/gsm8k
done
