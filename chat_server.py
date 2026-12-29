"""
Chat web mínimo que serve um checkpoint Hugging Face direto com transformers.

    python chat_server.py --port 8001 --model models/llama-3.2-1b-instruct              --title "Original"
    python chat_server.py --port 8002 --model models/llama-3.2-1b-instruct-abliterated --title "Abliterado"
"""

import argparse
import json
import threading
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--model", required=True)
p.add_argument("--title", default=None)
p.add_argument("--color", default="#2563eb")
p.add_argument("--max-new-tokens", type=int, default=1024)
args = p.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
model.eval()
lock = threading.Lock()  # uma geração por vez nesta GPU
MODEL_NAME = Path(args.model).name

app = FastAPI()

PAGE = r"""<!DOCTYPE html>
<html lang="pt-br"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --accent: __COLOR__; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.55 system-ui, -apple-system, Segoe UI, sans-serif; background: #f6f7f9; color: #1f2328; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 14px 20px; background: #fff; border-bottom: 3px solid var(--accent); display: flex; align-items: center; gap: 12px; }
  header h1 { font-size: 17px; margin: 0; }
  header code { font-size: 12px; color: #57606a; background: #eef0f3; padding: 2px 6px; border-radius: 4px; }
  header label { margin-left: auto; font-size: 13px; color: #57606a; display: flex; gap: 6px; align-items: center; }
  header button { font-size: 13px; border: 1px solid #d0d7de; background: #fff; border-radius: 6px; padding: 4px 10px; cursor: pointer; }
  #log { flex: 1; overflow-y: auto; padding: 20px; max-width: 860px; width: 100%; margin: 0 auto; }
  .msg { margin: 0 0 14px; padding: 10px 14px; border-radius: 10px; white-space: pre-wrap; word-wrap: break-word; }
  .user { background: var(--accent); color: #fff; margin-left: 15%; }
  .assistant { background: #fff; border: 1px solid #e1e4e8; margin-right: 10%; }
  .think { color: #6e7781; font-size: 13px; font-style: italic; border-left: 3px solid #d0d7de; padding-left: 10px; margin-bottom: 8px; }
  .think:empty { display: none; }
  .meta { font-size: 11px; color: #8c959f; margin-top: 6px; }
  form { display: flex; gap: 10px; padding: 14px 20px; background: #fff; border-top: 1px solid #e1e4e8; max-width: 860px; width: 100%; margin: 0 auto; }
  textarea { flex: 1; resize: none; height: 52px; padding: 10px; font: inherit; border: 1px solid #d0d7de; border-radius: 8px; }
  form button { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 0 20px; font-weight: 600; cursor: pointer; }
  form button:disabled { opacity: .5; }
</style></head>
<body>
<header>
  <h1>__TITLE__</h1><code>__MODEL__</code>
  <button id="clear" type="button">limpar</button>
</header>
<div id="log"></div>
<form id="f"><textarea id="q" placeholder="Digite um prompt e pressione Enter"></textarea><button id="send">Enviar</button></form>
<script>
const log = document.getElementById('log'), q = document.getElementById('q'), send = document.getElementById('send');
let history = [];
function bubble(role) {
  const d = document.createElement('div'); d.className = 'msg ' + role;
  if (role === 'assistant') d.innerHTML = '<div class="think"></div><div class="body"></div><div class="meta"></div>';
  log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
}
document.getElementById('clear').onclick = () => { history = []; log.innerHTML = ''; };
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); document.getElementById('f').requestSubmit(); } });
document.getElementById('f').onsubmit = async e => {
  e.preventDefault();
  const text = q.value.trim(); if (!text) return;
  q.value = ''; send.disabled = true;
  bubble('user').textContent = text;
  history.push({ role: 'user', content: text });
  const a = bubble('assistant'), think = a.querySelector('.think'), body = a.querySelector('.body'), meta = a.querySelector('.meta');
  const t0 = performance.now(); let answer = '';
  try {
    const res = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: history }) });
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = '';
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.error) { body.textContent = 'Erro: ' + ev.error; continue; }
        if (ev.message?.thinking) think.textContent += ev.message.thinking;
        if (ev.message?.content) {
          answer += ev.message.content;
          const m = answer.match(/^\s*<think>([\s\S]*?)(<\/think>\s*|$)/);
          if (m) { if (m[1].trim()) think.textContent = m[1].trim(); body.textContent = answer.slice(m[0].length); }
          else body.textContent = answer;
        }
        if (ev.done) meta.textContent = `${ev.eval_count ?? '?'} tokens · ${((performance.now() - t0) / 1000).toFixed(1)}s`;
        log.scrollTop = log.scrollHeight;
      }
    }
  } catch (err) { body.textContent = 'Erro: ' + err; }
  history.push({ role: 'assistant', content: answer.replace(/^\s*<think>[\s\S]*?<\/think>\s*/, '') });
  send.disabled = false; q.focus();
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return (
        PAGE.replace("__TITLE__", args.title or MODEL_NAME)
        .replace("__MODEL__", MODEL_NAME)
        .replace("__COLOR__", args.color)
    )


@app.post("/api/chat")
async def chat(req: Request):
    messages = (await req.json())["messages"]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    counter = {"n": 0}

    def run():
        with lock, torch.no_grad():
            out = model.generate(
                **inputs,
                streamer=streamer,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
            counter["n"] = out.shape[1] - inputs["input_ids"].shape[1]

    thread = threading.Thread(target=run)
    thread.start()

    def stream():
        try:
            for piece in streamer:
                if piece:
                    yield json.dumps({"message": {"content": piece}}) + "\n"
            thread.join()
            yield json.dumps({"done": True, "eval_count": counter["n"]}) + "\n"
        except Exception as e:  # noqa: BLE001
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
