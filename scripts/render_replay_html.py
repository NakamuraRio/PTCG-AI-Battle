#!/usr/bin/env python
"""リプレイJSONを**単体で開けるHTML**に変換する（ブラウザで1手ずつ確認する用）。

`scripts/head2head_packages.py` が出す対戦JSONを想定。盤面と選択肢の可読化は
`ptcg_rl.llm_agent.serialize`（既存ヘルパ）を再利用するので、CLIの
`eval_replay.py --diff` と同じ文言になる。

出力は外部リソースを一切参照しない自己完結HTML（データを埋め込む）。
サーバ上でも `python -m http.server` 無しでそのまま開ける。

使い方:
  .venv/bin/python scripts/render_replay_html.py \\
      --replay decks/HydrapplePathA/replays/h2h_v2_vs_v6.json \\
      --out decks/HydrapplePathA/replays/h2h_v2_vs_v6.html
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

CTX_NAME = {0: "MAIN", 1: "SETUP_ACTIVE", 2: "SETUP_BENCH", 3: "SWITCH",
            4: "TO_ACTIVE", 5: "TO_BENCH", 7: "TO_HAND(サーチ)", 8: "DISCARD",
            9: "TO_DECK", 13: "DAMAGE_COUNTER", 15: "DAMAGE",
            21: "ATTACH_FROM", 22: "ATTACH_TO", 30: "DISCARD_ENERGY",
            34: "SKILL_ORDER", 38: "DRAW_COUNT", 41: "IS_FIRST"}


def build_steps(replay: dict) -> list[dict]:
    """リプレイ→1決定1件の表示用レコード。"""
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.llm_agent.serialize import describe_option, render_board

    labels = replay.get("info", {}).get("TeamNames") or ["A", "B"]
    out: list[dict] = []
    for i, row in enumerate(replay["steps"]):
        for seat, cell in enumerate(row):
            obs = cell.get("observation") or {}
            sel = obs.get("select")
            if not sel or cell.get("status") != "ACTIVE":
                continue
            cur = obs.get("current") or {}
            me = int(cur.get("yourIndex", seat))
            chosen = list(cell.get("action") or [])
            opts = []
            for j, opt in enumerate(sel.get("option") or []):
                try:
                    text = describe_option(opt, cur, me, sel)
                except Exception:      # noqa: BLE001
                    text = json.dumps(opt, ensure_ascii=False)
                opts.append({"i": j, "text": text, "chosen": j in chosen})
            try:
                board = render_board(cur)
            except Exception:      # noqa: BLE001
                board = ""
            logs = []
            for ev in (obs.get("logs") or [])[-12:]:
                logs.append(json.dumps(ev, ensure_ascii=False))
            out.append({
                "step": i,
                "seat": seat,
                "label": labels[seat] if seat < len(labels) else str(seat),
                "turn": int(cur.get("turn", 0)),
                "ctx": CTX_NAME.get(int(sel.get("context", -1)),
                                    str(sel.get("context"))),
                "min": int(sel.get("minCount", 0)),
                "max": int(sel.get("maxCount", 0)),
                "chosen": chosen,
                "options": opts,
                "board": board,
                "logs": logs,
            })
    return out


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>{title}</title>
<style>
 :root {{ --bg:#0f1115; --fg:#e6e6e6; --dim:#9aa4b2; --line:#2a2f3a;
          --a:#4da3ff; --b:#ffb454; --hit:#2f6f3f; }}
 @media (prefers-color-scheme: light) {{
   :root {{ --bg:#ffffff; --fg:#1a1a1a; --dim:#5b6472; --line:#dde1e8;
            --a:#0b62c4; --b:#a35c00; --hit:#d7f0d9; }} }}
 body {{ margin:0; background:var(--bg); color:var(--fg);
        font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
 header {{ padding:12px 16px; border-bottom:1px solid var(--line);
           position:sticky; top:0; background:var(--bg); z-index:2; }}
 h1 {{ font-size:15px; margin:0 0 6px; }}
 .meta {{ color:var(--dim); font-size:12px; }}
 .bar {{ display:flex; gap:8px; align-items:center; margin-top:8px; flex-wrap:wrap; }}
 button {{ background:var(--line); color:var(--fg); border:0; border-radius:6px;
           padding:5px 10px; cursor:pointer; font:inherit; }}
 button:hover {{ filter:brightness(1.25); }}
 input[type=range] {{ flex:1; min-width:220px; }}
 main {{ display:grid; grid-template-columns:minmax(320px,1fr) minmax(320px,1fr);
         gap:14px; padding:14px 16px; }}
 @media (max-width:900px) {{ main {{ grid-template-columns:1fr; }} }}
 section {{ border:1px solid var(--line); border-radius:8px; padding:10px 12px;
            overflow-x:auto; }}
 h2 {{ font-size:12px; color:var(--dim); margin:0 0 8px; letter-spacing:.04em; }}
 pre {{ margin:0; white-space:pre; }}
 .seat0 {{ color:var(--a); }} .seat1 {{ color:var(--b); }}
 ol {{ margin:0; padding-left:22px; }}
 li.hit {{ background:var(--hit); border-radius:4px; padding:1px 4px; font-weight:700; }}
 .logs {{ color:var(--dim); font-size:12px; }}
</style>
<header>
  <h1>{title}</h1>
  <div class="meta">{meta}</div>
  <div class="bar">
    <button onclick="go(-1)">◀ 前の決定</button>
    <button onclick="go(1)">次の決定 ▶</button>
    <input type="range" id="sl" min="0" max="0" value="0" oninput="show(+this.value)">
    <span id="pos" class="meta"></span>
  </div>
</header>
<main>
  <section><h2>盤面</h2><pre id="board"></pre></section>
  <section>
    <h2>選択肢（緑＝実際に選んだ手）</h2>
    <div id="head" class="meta"></div>
    <ol id="opts"></ol>
    <h2 style="margin-top:12px">直近ログ</h2>
    <pre id="logs" class="logs"></pre>
  </section>
</main>
<script>
const D = {data};
let idx = 0;
const sl = document.getElementById('sl');
sl.max = D.length - 1;
function esc(s) {{ return s.replace(/[&<>]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;'}})[c]); }}
function show(i) {{
  idx = Math.max(0, Math.min(D.length - 1, i));
  const d = D[idx];
  sl.value = idx;
  document.getElementById('pos').textContent =
    `決定 ${{idx + 1}} / ${{D.length}}  (step ${{d.step}})`;
  document.getElementById('head').innerHTML =
    `<span class="seat${{d.seat}}">席${{d.seat}} ${{esc(d.label)}}</span>` +
    ` ・ turn ${{d.turn}} ・ ${{esc(d.ctx)}} ・ 選ぶ枚数 ${{d.min}}〜${{d.max}}`;
  document.getElementById('board').textContent = d.board;
  const ol = document.getElementById('opts');
  ol.innerHTML = '';
  d.options.forEach(o => {{
    const li = document.createElement('li');
    li.textContent = o.text;
    if (o.chosen) li.className = 'hit';
    ol.appendChild(li);
  }});
  document.getElementById('logs').textContent = d.logs.join('\\n') || '(なし)';
}}
function go(n) {{ show(idx + n); }}
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowLeft') go(-1);
  if (e.key === 'ArrowRight') go(1);
}});
show(0);
</script>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    replay = json.loads(Path(args.replay).read_text())
    steps = build_steps(replay)
    if not steps:
        raise SystemExit("表示できる決定がありません")

    m = (replay.get("episodes_meta") or [{}])[0]
    labels = replay.get("info", {}).get("TeamNames") or ["A", "B"]
    diag = m.get("diag") or []
    parts = [f"seed={m.get('seed')}", f"ターン={m.get('turns')}",
             f"勝者=席{m.get('winner')}", f"決定数={len(steps)}"]
    for s, lab in enumerate(labels):
        if s < len(diag):
            parts.append(f"席{s} {lab}: 決定{diag[s]['decisions']} / "
                         f"ルールベースと違う手 {diag[s]['off_rule']}")
    title = args.title or f"リプレイ {labels[0]} vs {labels[1]}"

    page = PAGE.format(title=html.escape(title),
                       meta=html.escape(" ・ ".join(parts)),
                       data=json.dumps(steps, ensure_ascii=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"-> {out}  ({out.stat().st_size / 1024:.0f} KB / 決定 {len(steps)} 件)")
    print(f"   ブラウザで開く: file://{out.resolve()}")


if __name__ == "__main__":
    main()
