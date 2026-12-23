"""T13(HTML版): ユーザー向けリプレイ検証資料を**自己完結HTML**で生成する。

要件（ユーザー要求・親経由 2026-08-10）:
  - 既存5試合すべて＋索引 index.html を results/board_reading/replay_oracle/ に
  - 外部依存なしの単一ファイル（CSSインライン）
  - ターンごとのセクション / 盤面要約 / 候補表（f1〜f5は**実ダメージ**表示）/
    教師の選択のハイライト / ✅🏆バッジ / 注目場面へのページ内アンカー
  - 索引には各試合の観点と注目場面への直リンク

`make_oracle_replay_doc.py`（Markdown版）と**同じ数値**を出す（表示形式だけが違う）。

使い方:
    .venv/bin/python scripts/make_oracle_replay_html.py
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading/replay_oracle"
OPT_ATTACK = 13
CTX = {0: "MAIN", 1: "初期バトル場", 2: "初期ベンチ", 3: "入替", 4: "バトル場へ",
       5: "ベンチへ", 7: "手札に加える(サーチ)", 8: "トラッシュ", 9: "山札へ",
       21: "エネの付け先", 22: "エネを選ぶ", 30: "エネをトラッシュ",
       34: "効果の順番", 38: "引く枚数", 41: "先攻を選ぶ"}

VIEWPOINTS = {
    "kangaskhan": "kangaskhan戦（指定）",
    "lethal_taken": "確実リーサルを取った試合",
    "boss_lethal": "ボスで呼んで勝ち切れる場面 (f5b)",
    "loss": "負け試合",
    # 対比用: 候補レベルでは f4 が未選択に見えるが、**同一ターン内で回収**した例。
    # 初版はこれを「センサスの見逃し」と誤ラベルしていた（2026-08-10 訂正）。
    "intraturn": "【対比】同一ターン内で回収した例（候補単位では見逃しに見える）",
    # センサス（訂正後9件）の**本物の見逃し**
    "missed1": "見逃し① 自壊なし（別機構）",
    "missed2": "見逃し② ボス自壊・負け試合",
    "missed3": "見逃し③ ボス自壊・負け試合",
    "missed4": "見逃し④ ボス自壊（最多相手）",
}

# 見逃し実例集に載せる観点（REV:14-3）
MISS_VIEWPOINTS = ("missed1", "missed2", "missed3", "missed4")

CSS = """
:root{
  --bg:#ffffff; --fg:#1b1f24; --muted:#5b6672; --line:#d7dde5;
  --panel:#f6f8fb; --accent:#0b62d0; --accent-soft:#e6f0fd;
  --pick:#fff7db; --pick-line:#e3b341; --ko:#0f7b4f; --lethal:#a3341c;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#12161b; --fg:#e6edf3; --muted:#9aa7b4; --line:#2b333d;
    --panel:#1a2027; --accent:#5fa8ff; --accent-soft:#16283f;
    --pick:#3a3117; --pick-line:#9c7a20; --ko:#4ec98b; --lethal:#ff8a6a;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
  font:15px/1.65 system-ui,-apple-system,"Segoe UI","Hiragino Sans","Noto Sans JP",sans-serif;}
.wrap{max-width:1080px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:1.55rem;margin:0 0 6px;letter-spacing:.01em}
h2{font-size:1.15rem;margin:34px 0 10px;padding-top:10px;border-top:2px solid var(--line)}
h3{font-size:.98rem;margin:18px 0 8px;color:var(--muted);font-weight:600}
a{color:var(--accent)}
.sub{color:var(--muted);margin:0 0 18px}
.legend{background:var(--panel);border:1px solid var(--line);border-radius:10px;
  padding:12px 14px;margin:16px 0 22px;font-size:.9rem}
.legend code{font-family:var(--mono);background:var(--accent-soft);
  padding:1px 5px;border-radius:4px}
.nav{position:sticky;top:0;z-index:5;background:var(--bg);
  border-bottom:1px solid var(--line);padding:10px 0;margin-bottom:12px;
  display:flex;flex-wrap:wrap;gap:6px;font-size:.85rem}
.nav a{display:inline-block;padding:3px 9px;border:1px solid var(--line);
  border-radius:999px;text-decoration:none;background:var(--panel)}
.nav a.hot{border-color:var(--lethal);color:var(--lethal);font-weight:600}
.board{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0}
@media(max-width:720px){.board{grid-template-columns:1fr}}
.side{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.side .who{font-size:.78rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.side .mon{font-weight:700;font-size:1.02rem}
.side .meta{font-size:.86rem;color:var(--muted)}
.f6{background:var(--accent-soft);border:1px solid var(--line);border-radius:8px;
  padding:8px 12px;margin:8px 0;font-size:.9rem}
.f7{background:var(--panel);border:1px solid var(--line);border-radius:8px;
  padding:8px 12px;margin:8px 0;font-size:.9rem}
.f7.warn{border-left:4px solid var(--lethal);color:var(--lethal)}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:left;white-space:nowrap}
th{font-size:.78rem;color:var(--muted);font-weight:600;text-transform:uppercase;
  letter-spacing:.04em;background:var(--panel)}
td.num{font-family:var(--mono);text-align:right}
tr.pick{background:var(--pick);box-shadow:inset 3px 0 0 var(--pick-line)}
tr.pick td:first-child::after{content:" ←教師";color:var(--pick-line);font-weight:700;font-size:.8rem}
.badge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:.78rem;font-weight:700}
.b-ko{background:rgba(15,123,79,.14);color:var(--ko)}
.b-let{background:rgba(163,52,28,.14);color:var(--lethal)}
.pos{color:var(--ko)} .neg{color:var(--muted)}
.scene{border-left:4px solid var(--lethal);padding-left:12px;margin:22px 0 6px}
.scene h3{color:var(--lethal)}
.note{font-size:.86rem;color:var(--muted);margin:6px 0 0}
.turn{margin-top:26px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--panel)}
.card h3{margin:0 0 4px;color:var(--fg);font-size:1rem}
.card .vp{font-size:.82rem;color:var(--muted);margin-bottom:8px}
.card ul{margin:8px 0 0;padding-left:18px;font-size:.86rem}
.pill{display:inline-block;font-size:.75rem;padding:2px 8px;border-radius:999px;
  background:var(--accent-soft);color:var(--accent);margin-right:6px}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 4px}
.btn{display:inline-block;padding:6px 12px;border-radius:8px;text-decoration:none;
  font-size:.86rem;font-weight:600;background:var(--accent);color:#fff;border:1px solid var(--accent)}
.btn.alt{background:transparent;color:var(--accent)}
.btn.dis{background:var(--panel);color:var(--muted);border-color:var(--line)}
.caveat{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--muted);
  border-radius:8px;padding:10px 14px;margin:14px 0;font-size:.86rem;color:var(--muted)}
"""


def esc(x) -> str:
    return html.escape(str(x))


def _fmt_dmg(v: float, scale: float, signed: bool = False) -> str:
    if v == 0:
        return '<span class="neg">—</span>'
    d = v * scale
    s = f"{d:+.0f}" if signed else f"{d:.0f}"
    cls = "pos" if (signed and d > 0) else ""
    return f'<span class="{cls}">{s}</span>'


def render_game(rec, cards, atks) -> tuple[str, list[dict]]:
    """1試合のHTMLと、注目場面の一覧を返す。"""
    from ptcg_rl.board_reading import oracle_features as OF

    m = rec["meta"]
    won = m["winner"] == m["side"]
    body: list[str] = []
    scenes: list[dict] = []
    cur_turn = None
    sid = 0

    for dec in rec["decisions"]:
        obs = dec["obs"]
        cur = obs.get("current") or {}
        if not cur or not (cur.get("players") or []):
            continue
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        if not opts:
            continue
        me = int(cur["yourIndex"])
        ps, op = cur["players"][me], cur["players"][1 - me]
        f = OF.candidate_oracle_features(obs)
        s6 = OF.state_oracle_features(obs)
        try:
            from ptcg_rl.board_reading import deckout_oracle as _DO
            s7 = _DO.deckout_state_features(obs)
        except Exception:
            import numpy as _np
            s7 = _np.zeros(4, dtype="f4")
        # **山札の警戒/回避不能が立った決定は必ず載せる**（v3.4）。
        # 初版は「候補特徴が非ゼロ or MAIN」だけで絞っており、非MAIN文脈で
        # 立つ f7c/f7d の決定が資料から丸ごと落ちていた（検証層5の目的を潰す）。
        if not (f.any() or dec["context"] == 0 or s7[2] or s7[3]):
            continue
        sid += 1
        anchor = f"d{sid}"
        chosen = set(dec.get("chosen") or [])

        # 注目場面の判定
        # **2つの定義を区別して拾う**（ユーザーの混乱を避けるため）:
        #   候補f4基準 … damage_now（追加装着なし）でKO＋サイド取り切り
        #   閉包基準   … lethal() の certain_lethal（手札の草を貼り切った到達打点）。
        #                センサスの「確定リーサル」はこちら
        kind = None
        cert = None
        if dec["context"] == 0:
            try:
                from ptcg_rl.board_reading import lethal_oracle as _LO
                cert = _LO.lethal(obs)
            except Exception:
                cert = None
        if cert and cert.get("certain_lethal") and not f[:, 3].any():
            attacked = any(int((opts[i] or {}).get("type", -1)) == OPT_ATTACK
                           for i in chosen)
            kind = ("確定リーサル(閉包)を実行した" if attacked
                    else "確定リーサル(閉包)を見送った")
        if f[:, 3].any():
            took = any(i in chosen for i in range(len(f)) if f[i, 3])
            kind = ("確実リーサルを取った" if took else "確実リーサルを見送った")
        elif f[:, 5].any():
            took = any(i in chosen for i in range(len(f)) if f[i, 5])
            kind = ("ボスで勝ち切りを選んだ" if took
                    else "ボスの勝ち切り対象を選ばなかった")
        elif f[:, 2].any() and dec["context"] == 0:
            kind = None      # 確実KOだけなら注目にしない（数が多い）
        if kind is None and (s7[3] or s7[2]):
            kind = ("山札切れ回避不能" if s7[3] else "山札切れ警戒")
        if kind:
            scenes.append({"anchor": anchor, "turn": dec["turn"], "kind": kind})

        if dec["turn"] != cur_turn:
            cur_turn = dec["turn"]
            body.append(f'<h2 class="turn" id="t{cur_turn}">ターン {cur_turn}</h2>')

        act = (ps.get("active") or [None])[0]
        oa = (op.get("active") or [None])[0]
        an = esc(cards[act["id"]].name) if act else "—"
        on = esc(cards[oa["id"]].name) if oa else "—"
        wrap_open = '<div class="scene">' if kind else "<div>"
        body.append(f'{wrap_open}<h3 id="{anchor}">'
                    f'{"⚠ " + esc(kind) + " — " if kind else ""}'
                    f'決定 #{sid} <span class="pill">{esc(CTX.get(dec["context"], dec["context"]))}</span></h3>')
        body.append('<div class="board">')
        body.append(
            f'<div class="side"><div class="who">自分</div>'
            f'<div class="mon">{an}</div><div class="meta">'
            f'HP {act["hp"] if act else "—"} ／ エネ {len(act.get("energies") or []) if act else 0}個 '
            f'／ サイド残 <b>{len(ps.get("prize") or [])}</b> ／ ベンチ '
            f'{len([b for b in (ps.get("bench") or []) if b])}体 ／ 山札 '
            f'{ps.get("deckCount")}</div></div>')
        body.append(
            f'<div class="side"><div class="who">相手</div>'
            f'<div class="mon">{on}</div><div class="meta">'
            f'HP {oa["hp"] if oa else "—"} ／ エネ {len(oa.get("energies") or []) if oa else 0}個 '
            f'／ サイド残 <b>{len(op.get("prize") or [])}</b> ／ ベンチ '
            f'{len([b for b in (op.get("bench") or []) if b])}体</div></div>')
        body.append('</div>')
        body.append(
            f'<div class="f6">状態特徴 <b>f6</b>: min床 = <b>{s6[0]*OF.DMG_SCALE:.0f}</b> ダメージ'
            f' ／ 確実帯 = <b>{"はい" if s6[1] else "いいえ"}</b>'
            f'{" — この盤面は追加リソース無しで相手アクティブを倒せる" if s6[1] else ""}</div>')
        # v3.4: 山札切れ特徴 f7（C6のdeckout_oracle）。ビジュアライザの実残数と
        # 突き合わせられるよう、**現在の山札枚数も併記**する
        deck_now = ps.get("deckCount")
        warn = "f7 warn" if s7[2] else "f7"
        crit = " — <b>回避不能</b>（どう打っても次ターン切れ）" if s7[3] else (
            " — 次ターン切れの<b>警戒</b>" if s7[2] else "")
        body.append(
            f'<div class="{warn}">山札 <b>f7</b>: 現在 <b>{deck_now}</b>枚 → '
            f'次の自ターン開始時の予測 <b>{s7[0]*60:.0f}</b>枚'
            f'（校正床 {s7[1]*60:.0f}枚）{crit}</div>')

        body.append('<div class="tablewrap"><table><thead><tr>'
                    '<th>#</th><th>選択肢</th><th>f1 打点</th><th>f2 マージン</th>'
                    '<th>f3</th><th>f4</th><th>f5 ボス</th></tr></thead><tbody>')
        for i, o in enumerate(opts[:16]):
            t = int(o.get("type", -1))
            if t == OPT_ATTACK:
                a = atks.get(int(o.get("attackId") or 0))
                label = f'攻撃: <b>{esc(a.name if a else "?")}</b>'
            elif t == 7:
                hand = ps.get("hand") or []
                idx = o.get("index")
                cid = (hand[idx].get("id") if (idx is not None and idx < len(hand)
                                               and hand[idx]) else None)
                label = f'出す: {esc(cards[cid].name) if cid in cards else "?"}'
            elif t == 14:
                label = "ターン終了"
            else:
                tgt = OF._card_of_option(cur, o, me) if o.get("area") in (4, 5) else None
                label = (f'対象: <b>{esc(cards[tgt["id"]].name)}</b> HP{tgt["hp"]}'
                         if tgt else f"type={t}")
            cls = ' class="pick"' if i in chosen else ""
            f5 = ""
            if f[i, 4] or f[i, 5]:
                f5 = _fmt_dmg(f[i, 4], OF.DMG_SCALE, signed=True)
                if f[i, 5]:
                    f5 += ' <span class="badge b-let">🏆 勝ち切り</span>'
            body.append(
                f'<tr{cls}><td class="num">{i}</td><td>{label}</td>'
                f'<td class="num">{_fmt_dmg(f[i,0], OF.DMG_SCALE)}</td>'
                f'<td class="num">{_fmt_dmg(f[i,1], OF.DMG_SCALE, signed=True)}</td>'
                f'<td>{"<span class=\'badge b-ko\'>✅ 確実KO</span>" if f[i,2] else ""}</td>'
                f'<td>{"<span class=\'badge b-let\'>🏆 リーサル</span>" if f[i,3] else ""}</td>'
                f'<td class="num">{f5}</td></tr>')
        if len(opts) > 16:
            body.append(f'<tr><td>…</td><td colspan="6">他 {len(opts)-16} 候補は省略</td></tr>')
        body.append('</tbody></table></div></div>')

    nav = ['<div class="nav"><a href="index.html">← 索引</a>']
    for sc in scenes[:30]:
        nav.append(f'<a class="hot" href="#{sc["anchor"]}">T{sc["turn"]} {esc(sc["kind"])}</a>')
    nav.append('</div>')

    head = [
        f'<h1>{esc(m["game_key"])}</h1>',
        f'<p class="sub">相手 <b>{esc(m["opponent"])}</b> ／ '
        f'{"先攻" if m["side"] == m["first_player"] else "後攻"} ／ '
        f'結果 <b>{"勝ち" if won else "負け"}</b>（{m["turns"]}ターン） ／ '
        f'注目場面 {len(scenes)}件</p>',
        '<div class="legend">'
        '<b>見方</b>：<code>f1</code> 厳密打点（レベル1で実現ダメージとの一致率 '
        '<b>100.00%</b> を3,262攻撃で実測）／ <code>f2</code> 打点−相手残HP（＋なら倒せる）／ '
        '<code>f3</code> 確実KO（護り効果を確認済み）／ <code>f4</code> 確実リーサル'
        '（KO＋サイド取り切り＝その場で勝ち）／ <code>f5</code> ボスで呼んだ場合のマージンと勝ち切り／ '
        '<code>f6</code> 状態レベル（min床・確実帯）／ '
        '<code>f7</code> 山札切れ（次の自ターン開始時の枚数予測・校正床・警戒/回避不能）。<br>'
        '数値は<b>正規化前の実ダメージ</b>表示（モデルへは /340 で入ります）。'
        '黄色い行が教師の実際の選択です。</div>',
    ]
    return _page(esc(m["game_key"]), "".join(nav + head + body)), scenes


def _page(title: str, body: str) -> str:
    return (f'<!-- 自己完結HTML（外部依存なし） -->\n'
            f'<meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>{CSS}</style>'
            f'<div class="wrap">{body}</div>')


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.envs import sdk_adapter
    cards, atks = sdk_adapter.card_table(), sdk_adapter.attack_table()

    OUT.mkdir(parents=True, exist_ok=True)
    targets = []
    for md in sorted(OUT.glob("*.md")):
        if md.name == "README.md":
            continue
        # ファイル名は "<観点>_<game_key>" で、観点自体に "_" を含む
        # （boss_lethal / lethal_taken / lethal_missed）ため、既知の観点で前方一致させる
        stem = md.stem
        vp = next((v for v in sorted(VIEWPOINTS, key=len, reverse=True)
                   if stem.startswith(v + "_")), None)
        if vp is None:
            continue
        targets.append((vp, stem[len(vp) + 1:]))
    if not targets:
        print("対象の .md が無い（先に make_oracle_replay_doc 相当を実行）")
        return

    files = {f.name[:-len(".pkl.gz")]: f for f in battery.game_files(DATA)}
    cards_html = []
    miss_rows = []
    made = []
    for vp, key in targets:
        rec = battery.load_game(files[key])
        page, scenes = render_game(rec, cards, atks)
        out = OUT / f"{vp}_{key}.html"
        out.write_text(page)
        made.append(out)
        m = rec["meta"]
        links = "".join(
            f'<li><a href="{out.name}#{s["anchor"]}">T{s["turn"]} — {esc(s["kind"])}</a></li>'
            for s in scenes[:8]) or "<li>（注目場面なし）</li>"
        cabt = OUT / f"cabt_{vp}_{key}.html"
        board_link = (f'<a class="btn" href="{cabt.name}">▶ 盤面を見る（公式ビジュアライザ）</a>'
                      if cabt.exists() else
                      '<span class="btn dis">盤面（未生成）</span>')
        if vp in MISS_VIEWPOINTS:
            ms = [x for x in scenes if "見送" in x["kind"] or "選ばなかった" in x["kind"]]
            links_m = "".join(
                f'<a class="btn alt" href="{out.name}#{x["anchor"]}">'
                f'T{x["turn"]} 決定#{x["anchor"][1:]}</a>' for x in ms[:6]) \
                or '<span class="btn dis">該当なし</span>'
            miss_rows.append(
                f'<tr><td>{esc(VIEWPOINTS.get(vp, vp))}</td>'
                f'<td>{esc(m["opponent"])}</td>'
                f'<td>{"負け" if m["winner"] != m["side"] else "勝ち"}</td>'
                f'<td><div class="btns">{links_m}</div></td>'
                f'<td><a href="cabt_{vp}_{key}.html">盤面</a></td></tr>')
        cards_html.append(
            f'<div class="card"><h3>{esc(key)}</h3>'
            f'<div class="vp"><span class="pill">{esc(VIEWPOINTS.get(vp, vp))}</span>'
            f'相手 {esc(m["opponent"])} ／ '
            f'{"勝ち" if m["winner"] == m["side"] else "負け"}（{m["turns"]}T）'
            f' ／ 注目 {len(scenes)}件</div>'
            f'<div class="btns">{board_link}'
            f'<a class="btn alt" href="{out.name}">📊 特徴を見る（f1〜f6の注釈）</a></div>'
            f'<ul>{links}</ul></div>')

    # 見逃し実例集（センサスの本物の見逃し。決定ターンへの直リンク付き）
    mm_path = OUT / "_missed_meta.json"
    missed_rows = ""
    if mm_path.exists():
        import json as _json
        mm = _json.loads(mm_path.read_text())
        rs = []
        for name, d in sorted(mm.items()):
            vp2, _, key2 = name.partition("_")
            rs.append(
                f'<tr><td>{esc(VIEWPOINTS.get(vp2, vp2))}</td>'
                f'<td>{esc(d["opponent"])}</td>'
                f'<td>自席 player{d["side"]}／{"負け" if d["lost"] else "勝ち"}</td>'
                f'<td>{esc(d["self_destruct"])}</td>'
                f'<td class="num">{d.get("damage_closure")} ≥ HP{d.get("target_hp")}</td>'
                f'<td><a class="btn" href="cabt_{name}.html">▶ 盤面</a> '
                f'<a class="btn alt" href="{name}.html#t{d["global_turn"]}">'
                f'📊 見逃しターン T{d["global_turn"]} へ</a></td></tr>')
        missed_rows = (
            '<h2 id="missed">見逃し実例集（センサスの確定リーサル見逃し）</h2>'
            '<p class="sub">訂正後センサスの見逃し <b>9件/900試合（2.93%）</b> から、'
            '機構と相手が散るように4件を収録。実行自壊（不要なボスの指令でKO対象を'
            '引っ込める）が主機構で 8/9 を占めます。</p>'
            '<div class="caveat"><b>定義の注意</b>：「見逃し」は'
            '<b>ターン単位</b>の判定です（そのターンに確定リーサルがあり、'
            '教師がそのターンに攻撃して勝たなかった）。候補単位で f4 が未選択に見えても、'
            '<b>同じターンの後の決定で回収していれば見逃しではありません</b>。'
            'その対比例を「【対比】同一ターン内で回収した例」として併載しています'
            '（初版はこれを見逃しと誤ラベルしていました）。</div>'
            '<div class="tablewrap"><table><thead><tr>'
            '<th>観点</th><th>相手</th><th>自席／結果</th><th>実行自壊</th>'
            '<th>閉包打点 vs 対象HP</th><th>リンク</th>'
            '</tr></thead><tbody>' + "".join(rs) + '</tbody></table></div>')

    idx = _page("オラクル特徴 リプレイ検証", "".join([
        '<h1>オラクル特徴 リプレイ検証資料</h1>',
        '<p class="sub">v3.3 で注入した「自リーサル・オラクル」特徴が、'
        '実際の盤面でどう出るかを目視で確認するための資料です。</p>',
        '<div class="legend"><b>この資料で確認できること</b>：'
        '① 打点 <code>f1</code> が盤面と整合しているか ② 確実KO <code>f3</code>／'
        '確実リーサル <code>f4</code> の判定が妥当か ③ '
        '<b>教師の選択（黄色い行）と特徴が食い違う場面</b>＝特徴を入れる価値が出る箇所。<br>'
        '各試合に<b>2つのビュー</b>があります：<b>▶ 盤面を見る</b>（公式ビジュアライザで'
        '1手ずつ再生）と <b>📊 特徴を見る</b>（決定ごとの f1〜f6 と教師の選択を表で確認）。'
        '同じ試合・同じ手順なので、盤面で気になった手番を特徴側で突き合わせられます。<br>'
        'レベル1で damage_now は実現ダメージと <b>3,262/3,262 = 100.00%</b> 一致、'
        'G0 で残差土台の<b>分岐試合数 0/450</b> を実測済みです。</div>',
        '<div class="caveat"><b>既知の限界</b>：盤面ビュー（公式ビジュアライザ）は、'
        'cabt 側に乱数種を指定する口が無いため、engine_seeded で同一シード再走した記録を '
        'cabt リプレイ形式へ変換して載せています（5試合とも勝敗が元記録と一致することを確認済み）。'
        'その際 <code>steps[k]</code> の action/observation は空の骨組みにしているため、'
        'ステップごとの observation を参照する表示があれば空欄になることがあります。'
        '盤面の再生自体は <code>visualize</code> を使うので影響ありません。</div>',
        missed_rows,
        '<h2>全収録試合</h2>',
        '<div class="cards">', *cards_html, '</div>',
        '<h2>見逃し実例集（センサスの確定リーサル見逃し）</h2>',
        '<p class="sub">訂正後センサスの見逃しは <b>9件 / 確定リーサル307ターン（2.93%）</b>。'
        'そのうち4件を収載しています。<b>9件中8件がボスの指令でKO対象を引っ込める'
        '「実行自壊」</b>でした。リンクは<b>その見逃しが起きた決定</b>へ直接飛びます。</p>',
        '<div class="tablewrap"><table><thead><tr><th>観点</th><th>相手</th>'
        '<th>結果</th><th>見逃し決定への直リンク</th><th>盤面</th></tr></thead><tbody>',
        *miss_rows, '</tbody></table></div>',
        '<p class="note">同内容の Markdown 版（.md）も同じディレクトリに残置しています。</p>',
    ]))
    (OUT / "index.html").write_text(idx)
    made.append(OUT / "index.html")
    for p in made:
        print(p)


if __name__ == "__main__":
    main()
