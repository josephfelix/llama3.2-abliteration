#!/usr/bin/env bash
# Sobe os dois chats, cada um com seu modelo carregado na GPU (bf16, ~2,5 GB cada):
#   http://localhost:8001  -> Llama 3.2 1B Instruct original
#   http://localhost:8002  -> Llama 3.2 1B Instruct abliterado
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore

.venv/bin/python chat_server.py --port 8001 --model models/llama-3.2-1b-instruct \
  --title "Llama 3.2 1B · original" --color "#2563eb" &
.venv/bin/python chat_server.py --port 8002 --model models/llama-3.2-1b-instruct-abliterated \
  --title "Llama 3.2 1B · abliterado" --color "#dc2626" &

for port in 8001 8002; do
  until curl -sf "localhost:$port/" >/dev/null; do sleep 1; done
done
echo "original:   http://localhost:8001"
echo "abliterado: http://localhost:8002"
wait
