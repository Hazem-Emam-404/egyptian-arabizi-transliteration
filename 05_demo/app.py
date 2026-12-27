"""Local Flask web demo for Egyptian Arabizi -> Egyptian Arabic transliteration."""

import argparse
import threading
import webbrowser

from flask import Flask, jsonify, render_template_string, request

from demo_engine import init_models, transliterate

app = Flask(__name__)

EXAMPLES = [
    "ana 3ayz aroo7 el gam3a",
    "enta 3amel eh?",
    "ana mesh fahm el mawdoo3",
    "momken tesa3edny?",
    "el naharda kan youm gameel gedan w ro7na el nady ma3 so7abna",
    "el PDF da feeh kol el tafaseel 3an el project bta3na",
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Egyptian Arabizi to Arabic Transliteration</title>
<style>
  :root {
    --bg: #f4f6f9; --card: #ffffff; --primary: #1b365d;
    --accent: #2b6cb0; --accent-hover: #21538a; --border: #d9e2ec;
    --muted: #52606d; --chip: #edf2f7; --out-bg: #f8fafc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: var(--bg); color: #102a43; padding: 28px 16px 40px; }
  .container { max-width: 960px; margin: 0 auto; }
  header { background: linear-gradient(135deg, var(--primary), var(--accent)); color: #fff; border-radius: 14px; padding: 22px 26px; margin-bottom: 20px; }
  header h1 { margin: 0 0 6px; font-size: 1.5rem; }
  header p { margin: 0; font-size: 0.92rem; opacity: 0.92; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .badge { background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; display: flex; flex-direction: column; }
  .card-title { font-size: 0.88rem; font-weight: 700; color: var(--primary); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }
  textarea { width: 100%; min-height: 165px; resize: vertical; padding: 12px 14px; font-size: 1.04rem; line-height: 1.55; border: 1.5px solid var(--border); border-radius: 9px; font-family: inherit; outline: none; }
  textarea:focus { border-color: var(--accent); }
  .output-box { min-height: 165px; padding: 14px 16px; border: 1.5px solid var(--border); border-radius: 9px; background: var(--out-bg); direction: rtl; text-align: right; font-family: "Segoe UI", "Tahoma", "Arial", sans-serif; font-size: 1.3rem; line-height: 1.85; white-space: pre-wrap; word-break: break-word; flex-grow: 1; }
  .placeholder { color: #829ab1; font-size: 0.98rem; font-style: italic; }
  .controls { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  select { padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; font-size: 0.86rem; background: #fff; }
  button.primary { background: var(--accent); color: #fff; border: none; padding: 10px 20px; border-radius: 8px; font-size: 0.92rem; font-weight: 600; cursor: pointer; }
  button.primary:hover { background: var(--accent-hover); }
  button.primary:disabled { opacity: 0.6; cursor: wait; }
  button.secondary { background: var(--chip); color: var(--primary); border: 1px solid var(--border); padding: 7px 12px; border-radius: 8px; font-size: 0.83rem; font-weight: 600; cursor: pointer; }
  .meta-bar { margin-top: 12px; font-size: 0.82rem; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .examples { margin-top: 18px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .chip { background: var(--chip); border: 1px solid var(--border); border-radius: 999px; padding: 6px 13px; font-size: 0.85rem; cursor: pointer; }
  .chip:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Egyptian Arabizi &rarr; Egyptian Arabic Transliteration</h1>
    <p>From-scratch Neural Seq2Seq Bidirectional Ensemble (BPE-16k)</p>
    <div class="badges">
      <span class="badge">Conformer L2R + Transformer L2R + Conformer R2L</span>
      <span class="badge">Device: {{ meta.device }}</span>
      <span class="badge">{{ meta.total_params_m }}M Params</span>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="card-title"><span>Input (Arabizi / Franco)</span><button class="secondary" type="button" onclick="clearAll()">Clear</button></div>
      <textarea id="francoInput" placeholder="e.g. ana 3ayz aroo7 el gam3a"></textarea>
      <div class="controls">
        <select id="modeSelect">
          <option value="ensemble" selected>3-Model Bidirectional Ensemble</option>
          <option value="fast">Fast Single Conformer</option>
        </select>
        <select id="beamSelect">
          <option value="4">Beam = 4</option>
          <option value="6">Beam = 6</option>
          <option value="8" selected>Beam = 8</option>
        </select>
        <button id="runBtn" class="primary" type="button" onclick="runTransliterate()">Transliterate</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Output (Egyptian Arabic)</span><button class="secondary" type="button" onclick="copyOutput()">Copy</button></div>
      <div id="arabicOutput" class="output-box"><span class="placeholder">Arabic output will appear here...</span></div>
      <div class="meta-bar"><span id="statusText">Ready (loaded in {{ meta.load_sec }}s)</span><span id="latencyText"></span></div>
    </div>
  </div>

  <div class="examples">
    <div class="card-title" style="margin-bottom:0;">Examples</div>
    <div class="chips">
      {% for ex in examples %}
      <button class="chip" type="button" onclick="useExample(this.dataset.text)" data-text="{{ ex }}">{{ ex }}</button>
      {% endfor %}
    </div>
  </div>
</div>
<script>
const inputEl = document.getElementById("francoInput"), outputEl = document.getElementById("arabicOutput");
const statusEl = document.getElementById("statusText"), latencyEl = document.getElementById("latencyText"), runBtn = document.getElementById("runBtn");
inputEl.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runTransliterate(); });
function useExample(t) { inputEl.value = t; runTransliterate(); }
function clearAll() { inputEl.value = ""; outputEl.innerHTML = '<span class="placeholder">Arabic output will appear here...</span>'; statusEl.textContent = "Ready"; latencyEl.textContent = ""; }
async function copyOutput() { const t = outputEl.innerText.trim(); if (t && !outputEl.querySelector(".placeholder")) { await navigator.clipboard.writeText(t); statusEl.textContent = "Copied!"; } }
async function runTransliterate() {
  const text = inputEl.value.trim(); if (!text) return;
  runBtn.disabled = true; statusEl.textContent = "Running..."; latencyEl.textContent = "";
  try {
    const resp = await fetch("/api/transliterate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode: document.getElementById("modeSelect").value, beam_size: parseInt(document.getElementById("beamSelect").value, 10) })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || "Inference error");
    outputEl.textContent = d.output; statusEl.textContent = d.mode_label; latencyEl.textContent = d.elapsed_sec.toFixed(2) + "s";
  } catch (e) { statusEl.textContent = "Error: " + e.message; }
  finally { runBtn.disabled = false; }
}
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE, meta=init_models(), examples=EXAMPLES)


@app.route("/api/transliterate", methods=["POST"])
def api_transliterate():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(transliterate(str(payload.get("text", "")), mode=str(payload.get("mode", "ensemble")), beam_size=payload.get("beam_size")))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


def main():
    p = argparse.ArgumentParser(description="Egyptian Arabizi -> Arabic Web Demo")
    p.add_argument("--models-dir", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    meta = init_models(args.models_dir)
    url = f"http://{args.host}:{args.port}"
    print(f"Demo ready at {url} | {meta['device']} | {meta['total_params_m']}M params (loaded in {meta['load_sec']}s)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
