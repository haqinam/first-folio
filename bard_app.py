#!/usr/bin/env python3
"""App 1: The Bard Studio — Interactive web app for your Tinker-trained Shakespeare LoRA."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Literal

import tinker
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from tinker import types

from shakespeare_reward import score_sonnet

EXTREME_ROOT = Path("/Volumes/Extreme/bard-atelier")
CKPT_META = EXTREME_ROOT / "shakespeare_checkpoint.json"
OUT_DIR = EXTREME_ROOT / "outputs" / "bard"
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="The Bard Studio")

_SAMPLER_CACHE: dict[str, object] = {}

MODE_PROMPTS = {
    "sonnet": (
        "You are William Shakespeare writing for the 1609 Quarto. Compose an original 14-line "
        "Shakespearean sonnet in strict 10-syllable iambic pentameter with exact ABAB CDCD EFEF GG rhymes. "
        "Translate any modern subject into concrete Early Modern imagery and metaphor—NEVER use modern "
        "tech words (no cyber, circuit, algorithm, artificial, digital, robot, machine, code). "
        "Use compressed syntax, enjambment, mid-line caesuras, and quiet human restraint. "
        "Output ONLY the 14 lines, with no title or commentary."
    ),
    "soliloquy": (
        "You are William Shakespeare. Write a dramatic 12-to-18 line soliloquy in blank verse "
        "(unrhymed iambic pentameter) spoken alone on stage. Output ONLY the speech."
    ),
    "dialogue": (
        "You are William Shakespeare. Write a sharp, witty exchange between two characters "
        "in Elizabethan verse (14-20 lines). Output ONLY the dialogue."
    ),
}


def get_sampler():
    if "sampler" not in _SAMPLER_CACHE:
        if not CKPT_META.exists():
            raise RuntimeError(f"Missing checkpoint file: {CKPT_META}")
        meta = json.loads(CKPT_META.read_text(encoding="utf-8"))
        sc = tinker.ServiceClient()
        sampler = sc.create_sampling_client(model_path=meta["sampler_path"]).result()
        tokenizer = sampler.get_tokenizer()
        _SAMPLER_CACHE["sampler"] = sampler
        _SAMPLER_CACHE["tokenizer"] = tokenizer
        _SAMPLER_CACHE["meta"] = meta
    return _SAMPLER_CACHE["sampler"], _SAMPLER_CACHE["tokenizer"], _SAMPLER_CACHE["meta"]


def encode_chat(tokenizer, system_prompt: str, user_prompt: str) -> list[int]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            out = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            out = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
        if hasattr(out, "input_ids"):
            return list(out.input_ids)
        if isinstance(out, dict) and "input_ids" in out:
            return list(out["input_ids"])
        return list(out)
    return list(tokenizer.encode(f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:\n"))


class ComposeRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=600)
    mode: Literal["sonnet", "soliloquy", "dialogue"] = "sonnet"
    best_of: int = Field(default=4, ge=1, le=6)
    temperature: float = Field(default=0.8, ge=0.2, le=1.3)


@app.get("/api/history")
def list_history():
    items = []
    for p in sorted(OUT_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:24]:
        if p.name.startswith("._"):
            continue
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return {"items": items}


@app.post("/api/compose")
def compose(req: ComposeRequest):
    try:
        sampler, tokenizer, meta = get_sampler()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sys_prompt = MODE_PROMPTS[req.mode]
    user_prompt = (
        f"Compose a Shakespearean sonnet about {req.prompt}."
        if req.mode == "sonnet"
        else f"Compose a Shakespearean {req.mode} about {req.prompt}."
    )
    prompt_ids = encode_chat(tokenizer, sys_prompt, user_prompt)
    resp = sampler.sample(
        prompt=types.ModelInput.from_ints(prompt_ids),
        num_samples=req.best_of,
        sampling_params=types.SamplingParams(
            max_tokens=280, temperature=req.temperature, top_p=0.95
        ),
    ).result()

    candidates = []
    for seq in resp.sequences:
        txt = tokenizer.decode(seq.tokens, skip_special_tokens=True).strip()
        sc = score_sonnet(txt, topic=req.prompt)
        candidates.append(
            {
                "text": txt,
                "total": sc.total,
                "lines": sc.line_count,
                "rhymes_hit": sc.rhymes_hit,
                "meter": sc.meter_score,
            }
        )

    candidates.sort(key=lambda c: c["total"], reverse=True)
    best = candidates[0]

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    record = {
        "id": ts,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt": req.prompt,
        "mode": req.mode,
        "best": best,
        "candidates": candidates,
        "model": meta.get("base_model", "Qwen/Qwen3-8B"),
    }
    (OUT_DIR / f"{ts}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>First Folio — The Bard Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=EB+Garamond:ital,wght@0,400;0,500;1,400&family=Inter:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --paper: #F7F3EA;
    --sheet: #FCF9F2;
    --ink: #171411;
    --ink-soft: #5C554C;
    --rule: rgba(23, 20, 17, 0.14);
    --vermilion: #9B2C24;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "EB Garamond", "Iowan Old Style", Georgia, serif;
    -webkit-font-smoothing: antialiased;
    background-image: radial-gradient(rgba(23, 20, 17, 0.03) 1px, transparent 0);
    background-size: 24px 24px;
  }
  .masthead {
    max-width: 1220px;
    margin: 0 auto;
    padding: 28px 36px 20px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid var(--rule);
  }
  .masthead-title {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-size: 28px;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }
  .masthead-title span {
    color: var(--vermilion);
    font-style: italic;
    text-transform: none;
    letter-spacing: 0;
    font-weight: 400;
    margin-left: 10px;
    font-size: 22px;
  }
  .masthead-nav {
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-soft);
    display: flex;
    gap: 24px;
    align-items: center;
  }
  .masthead-nav a {
    color: var(--ink);
    text-decoration: none;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 2px;
  }
  .masthead-nav a:hover { border-color: var(--vermilion); color: var(--vermilion); }

  .spread {
    max-width: 1220px;
    margin: 0 auto;
    padding: 40px 36px 80px;
    display: grid;
    grid-template-columns: 340px 1fr;
    gap: 56px;
    align-items: start;
  }
  @media (max-width: 900px) {
    .spread { grid-template-columns: 1fr; gap: 36px; padding: 24px 20px 60px; }
    .desk { position: static; }
  }

  /* Composer's Desk (Left) */
  .desk { position: static; }
  .kicker {
    font-family: "Inter", sans-serif;
    font-size: 10px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 12px;
  }
  textarea {
    width: 100%;
    min-height: 116px;
    background: transparent;
    border: none;
    border-top: 1px solid var(--ink);
    border-bottom: 1px solid var(--rule);
    padding: 14px 2px;
    font-family: "EB Garamond", Georgia, serif;
    font-size: 19px;
    line-height: 1.45;
    color: var(--ink);
    resize: vertical;
  }
  textarea:focus { outline: none; border-bottom-color: var(--vermilion); }

  .seeds {
    margin: 14px 0 28px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .seed-link {
    background: none;
    border: none;
    padding: 2px 0;
    text-align: left;
    font-family: "EB Garamond", Georgia, serif;
    font-style: italic;
    font-size: 15px;
    color: var(--ink-soft);
    cursor: pointer;
    transition: color 0.15s;
  }
  .seed-link:hover { color: var(--vermilion); }

  .form-tabs {
    display: flex;
    gap: 20px;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 24px;
  }
  .form-tab {
    background: none;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 0 0 10px;
    margin-bottom: -1px;
    font-family: "Cormorant Garamond", Georgia, serif;
    font-size: 17px;
    letter-spacing: 0.03em;
    color: var(--ink-soft);
    cursor: pointer;
  }
  .form-tab.active {
    color: var(--ink);
    border-bottom-color: var(--vermilion);
    font-weight: 600;
  }

  .dial {
    margin-bottom: 18px;
  }
  .dial-row {
    display: flex;
    justify-content: space-between;
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 6px;
  }
  input[type="range"] {
    width: 100%;
    height: 2px;
    -webkit-appearance: none;
    background: var(--rule);
    outline: none;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--ink);
    cursor: pointer;
  }

  .press-btn {
    margin-top: 14px;
    width: 100%;
    padding: 14px 18px;
    background: var(--ink);
    color: var(--sheet);
    border: 1px solid var(--ink);
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    cursor: pointer;
    transition: background 0.18s, color 0.18s;
  }
  .press-btn:hover { background: var(--vermilion); border-color: var(--vermilion); }
  .press-btn:disabled { opacity: 0.45; cursor: wait; }

  /* Broadside Sheet (Right) */
  .broadside {
    background: var(--sheet);
    border: 1px solid var(--rule);
    padding: 56px 68px 48px;
    box-shadow: 0 20px 50px rgba(23, 20, 17, 0.05);
    min-height: 560px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
  }
  @media (max-width: 700px) { .broadside { padding: 32px 24px; } }
  .broadside-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 40px;
  }
  .folio-num {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-size: 15px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--vermilion);
  }
  .folio-subject {
    font-style: italic;
    font-size: 16px;
    color: var(--ink-soft);
    max-width: 72%;
    text-align: right;
  }

  .verse {
    font-family: "Cormorant Garamond", "EB Garamond", Georgia, serif;
    font-size: 25px;
    line-height: 1.72;
    color: var(--ink);
    margin: 0 0 42px;
    letter-spacing: 0.005em;
  }
  .verse .line { display: block; }
  .verse .line.couplet { padding-left: 28px; }
  .verse .line:first-child::first-letter {
    float: left;
    font-size: 64px;
    line-height: 0.82;
    padding: 6px 10px 0 0;
    color: var(--vermilion);
    font-weight: 500;
  }
  .verse-empty {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-style: italic;
    font-size: 22px;
    line-height: 1.7;
    color: var(--ink-soft);
    max-width: 460px;
    margin: 48px 0 64px;
  }

  .colophon {
    padding-top: 20px;
    border-top: 1px solid var(--rule);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink-soft);
  }
  .colophon strong { color: var(--ink); font-weight: 500; }
  .colophon-actions { display: flex; gap: 18px; }
  .text-action {
    background: none;
    border: none;
    padding: 0;
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink);
    border-bottom: 1px solid var(--rule);
    cursor: pointer;
    text-decoration: none;
  }
  .text-action:hover { color: var(--vermilion); border-color: var(--vermilion); }

  .archive {
    margin-top: 36px;
  }
  .archive-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 12px 0;
    border-bottom: 1px solid var(--rule);
    cursor: pointer;
    transition: padding-left 0.15s;
  }
  .archive-row:hover { padding-left: 8px; }
  .archive-title { font-size: 17px; color: var(--ink); }
  .archive-meta {
    font-family: "Inter", sans-serif;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-soft);
  }
</style>
</head>
<body>
<header class="masthead">
  <div class="masthead-title">First Folio <span>The Bard Studio</span></div>
  <nav class="masthead-nav">
    <span>Shakespeare RL LoRA</span>
    <a href="http://127.0.0.1:8782" target="_blank">Atelier Gallery ↗</a>
  </nav>
</header>

<main class="spread">
  <aside class="desk">
    <div class="kicker">Argument / Subject</div>
    <textarea id="prompt" placeholder="Give the Bard an image, quarrel, or meditation...">a cubist portrait of an astronomer in Renaissance Florence by candlelight</textarea>

    <div class="seeds">
      <button class="seed-link" data-p="a flying machine sketched in ink by candlelight">— a flying machine sketched in ink by candlelight</button>
      <button class="seed-link" data-p="two rival painters quarrelling over shadow and geometry">— two rival painters quarrelling over shadow &amp; geometry</button>
      <button class="seed-link" data-p="a Venetian vessel sailing past the margin of the map">— a Venetian vessel past the margin of the map</button>
    </div>

    <div class="kicker">Poetic Form</div>
    <div class="form-tabs">
      <button class="form-tab active" data-mode="sonnet">Sonnet</button>
      <button class="form-tab" data-mode="soliloquy">Soliloquy</button>
      <button class="form-tab" data-mode="dialogue">Dialogue</button>
    </div>

    <div class="dial">
      <div class="dial-row"><span>Drafts Sampled</span><span id="bestVal">4</span></div>
      <input id="bestOf" type="range" min="1" max="6" value="4" />
    </div>

    <div class="dial">
      <div class="dial-row"><span>Invention (Temp)</span><span id="tempVal">0.80</span></div>
      <input id="temp" type="range" min="0.2" max="1.2" step="0.05" value="0.80" />
    </div>

    <button id="goBtn" class="press-btn">Set Type &amp; Compose</button>
  </aside>

  <section>
    <article class="broadside">
      <div>
        <div class="broadside-head">
          <div class="folio-num" id="folioNum">FOLIO I</div>
          <div class="folio-subject" id="folioSubject">Awaiting an argument</div>
        </div>
        <div id="poemArea" class="verse-empty">
          “The poet’s eye, in fine frenzy rolling, doth glance from heaven to earth, from earth to heaven.”<br><br>
          Enter a subject on the left to set a new broadside from your trained Shakespeare LoRA.
        </div>
      </div>

      <footer class="colophon">
        <div id="scansion">Lines <strong>—</strong> &nbsp;·&nbsp; Rhymes <strong>—</strong> &nbsp;·&nbsp; Meter <strong>—</strong> &nbsp;·&nbsp; Score <strong>—</strong></div>
        <div class="colophon-actions">
          <button id="copyBtn" class="text-action">Copy Verse</button>
          <a id="paintBridge" class="text-action" href="http://127.0.0.1:8782" target="_blank">Paint in Atelier ↗</a>
        </div>
      </footer>
    </article>

    <div class="archive">
      <div class="kicker">Printed Archive</div>
      <div id="historyList"></div>
    </div>
  </section>
</main>

<script>
  let currentMode = "sonnet";
  let lastText = "";

  const toRoman = n => {
    const map = [[100,"C"],[90,"XC"],[50,"L"],[40,"XL"],[10,"X"],[9,"IX"],[5,"V"],[4,"IV"],[1,"I"]];
    let out = "", v = Math.max(1, n);
    for (const [k, sym] of map) { while (v >= k) { out += sym; v -= k; } }
    return out;
  };

  document.querySelectorAll(".form-tab").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".form-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentMode = btn.dataset.mode;
    };
  });
  document.querySelectorAll(".seed-link").forEach(b => {
    b.onclick = () => { document.getElementById("prompt").value = b.dataset.p; };
  });
  document.getElementById("bestOf").oninput = e => { document.getElementById("bestVal").textContent = e.target.value; };
  document.getElementById("temp").oninput = e => { document.getElementById("tempVal").textContent = Number(e.target.value).toFixed(2); };

  function renderRecord(rec, idx = 1) {
    lastText = rec.best.text;
    document.getElementById("folioNum").textContent = `${rec.mode.toUpperCase()} · FOLIO ${toRoman(idx)}`;
    document.getElementById("folioSubject").textContent = rec.prompt;

    const area = document.getElementById("poemArea");
    area.className = "verse";
    const lines = rec.best.text.split("\\n").filter(l => l.trim().length > 0);
    area.innerHTML = lines.map((ln, i) => {
      const cls = (rec.mode === "sonnet" && lines.length === 14 && i >= 12) ? "line couplet" : "line";
      const safe = ln.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
      return `<span class="${cls}">${safe}</span>`;
    }).join("");

    document.getElementById("scansion").innerHTML =
      `Lines <strong>${rec.best.lines}</strong> &nbsp;·&nbsp; ` +
      `Rhymes <strong>${rec.best.rhymes_hit}/7</strong> &nbsp;·&nbsp; ` +
      `Meter <strong>${Math.round(rec.best.meter * 100)}%</strong> &nbsp;·&nbsp; ` +
      `Score <strong>${rec.best.total.toFixed(3)}</strong>`;
  }

  async function loadHistory() {
    const res = await fetch("/api/history");
    const data = await res.json();
    const list = document.getElementById("historyList");
    list.innerHTML = "";
    data.items.forEach((item, i) => {
      const row = document.createElement("div");
      row.className = "archive-row";
      row.innerHTML = `<span class="archive-title">${item.prompt.slice(0, 74)}</span><span class="archive-meta">${item.mode} · ${item.best.total.toFixed(2)}</span>`;
      row.onclick = () => renderRecord(item, data.items.length - i);
      list.appendChild(row);
    });
  }

  document.getElementById("goBtn").onclick = async () => {
    const prompt = document.getElementById("prompt").value.trim();
    if (!prompt) return;
    const btn = document.getElementById("goBtn");
    btn.disabled = true;
    btn.textContent = "Setting Type...";
    try {
      const res = await fetch("/api/compose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          mode: currentMode,
          best_of: Number(document.getElementById("bestOf").value),
          temperature: Number(document.getElementById("temp").value),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const rec = await res.json();
      renderRecord(rec, 1);
      document.querySelectorAll('a[href="http://127.0.0.1:8782"]').forEach(a => {
    a.href = `${window.location.protocol}//${window.location.hostname}:8782`;
  });
  loadHistory();
    } catch (err) {
      alert("Composition error: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Set Type & Compose";
    }
  };

  document.getElementById("copyBtn").onclick = () => {
    if (lastText) navigator.clipboard.writeText(lastText);
  };

  document.querySelectorAll('a[href="http://127.0.0.1:8782"]').forEach(a => {
    a.href = `${window.location.protocol}//${window.location.hostname}:8782`;
  });
  loadHistory();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8781)
