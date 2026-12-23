"""T13: ユーザー向けリプレイ検証資料（盤面 × 注入特徴）。

**評価しやすさが品質要件**（orders REV:13）。ユーザーが目視で
「この盤面で f1〜f5 がこの値になるのは妥当か」「教師の選択と整合しているか」を
1画面で追えることを最優先にする。

使い方:
    python scripts/make_oracle_replay_doc.py <game_key|--sample> [出力md]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"
OPT_ATTACK = 13
CTX = {0: "MAIN", 1: "初期バトル場", 2: "初期ベンチ", 3: "入替", 4: "バトル場へ",
       5: "ベンチへ", 7: "手札に加える(サーチ)", 8: "トラッシュ", 21: "エネ付け先",
       22: "エネを選ぶ", 30: "エネtrash"}


def render_game(rec, cards, atks) -> str:
    from ptcg_rl.board_reading import lethal_oracle as LO
    from ptcg_rl.board_reading import oracle_features as OF

    m = rec["meta"]
    L = [f"# リプレイ検証: {m['game_key']}", "",
         f"- 相手: **{m['opponent']}** / 先後: {'先攻' if m['side']==m['first_player'] else '後攻'}"
         f" / 結果: **{'勝ち' if m['winner']==m['side'] else '負け'}**（{m['turns']}ターン）",
         "- 打点式は `decks/HydrapplePathA/デッキリスト.md` カード知識ベースが正典。",
         "  レベル1で実現ダメージとの一致率 **100.00%**（3,262攻撃）を実測済み。", "",
         "**見方**: `f1`=厳密打点 / `f2`=打点−相手残HP（＋なら倒せる） / "
         "`f3`=確実KO / `f4`=確実リーサル（KO＋サイド取り切り） / "
         "`f5`=ボスで呼んだ場合のマージンとリーサル。", "",
         "> 値は正規化前の**実ダメージ**で表示しています（モデルへは /340 で入ります）。", ""]
    cur_turn = None
    for dec in rec["decisions"]:
        obs = dec["obs"]
        cur = obs.get("current") or {}
        if not cur or not (cur.get("players") or []):
            continue
        me = int(cur["yourIndex"])
        ps, op = cur["players"][me], cur["players"][1 - me]
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        if not opts:
            continue
        f = OF.candidate_oracle_features(obs)
        s6 = OF.state_oracle_features(obs)
        interesting = bool(f.any()) or dec["context"] == 0
        if not interesting:
            continue
        if dec["turn"] != cur_turn:
            cur_turn = dec["turn"]
            L += ["", f"---", "", f"## ターン {cur_turn}", ""]
        act = (ps.get("active") or [None])[0]
        oa = (op.get("active") or [None])[0]
        an = cards[act["id"]].name if act else "—"
        on = cards[oa["id"]].name if oa else "—"
        L += [f"### 決定 (文脈: {CTX.get(dec['context'], dec['context'])})", "",
              f"- 自分: **{an}** HP {act['hp'] if act else '—'} "
              f"エネ{act.get('energies') if act else []} / サイド残 "
              f"{len(ps.get('prize') or [])} / ベンチ "
              f"{len([b for b in (ps.get('bench') or []) if b])}体",
              f"- 相手: **{on}** HP {oa['hp'] if oa else '—'} "
              f"エネ{oa.get('energies') if oa else []} / サイド残 "
              f"{len(op.get('prize') or [])} / ベンチ "
              f"{len([b for b in (op.get('bench') or []) if b])}体",
              f"- 状態特徴 **f6**: min床 = **{s6[0]*OF.DMG_SCALE:.0f}** ダメージ / "
              f"確実帯 = **{'はい' if s6[1] else 'いいえ'}**", ""]
        L += ["| # | 選択肢 | f1 打点 | f2 マージン | f3 確実KO | f4 確実リーサル | f5 ボス | 教師 |",
              "|---|---|---|---|---|---|---|---|"]
        for i, o in enumerate(opts[:14]):
            t = int(o.get("type", -1))
            if t == OPT_ATTACK:
                a = atks.get(int(o.get("attackId") or 0))
                label = f"攻撃: {a.name if a else '?'}"
            elif t == 7:
                hand = ps.get("hand") or []
                idx = o.get("index")
                cid = hand[idx].get("id") if (idx is not None and idx < len(hand)
                                              and hand[idx]) else None
                label = f"出す: {cards[cid].name if cid in cards else '?'}"
            elif t == 14:
                label = "ターン終了"
            else:
                tgt = None
                if o.get("area") in (4, 5):
                    tgt = OF._card_of_option(cur, o, me)
                label = (f"対象: {cards[tgt['id']].name} HP{tgt['hp']}"
                         if tgt else f"type={t}")
            chosen = "**選択**" if i in (dec.get("chosen") or []) else ""
            f1 = f"{f[i,0]*OF.DMG_SCALE:.0f}" if f[i, 0] else "—"
            f2 = f"{f[i,1]*OF.DMG_SCALE:+.0f}" if f[i, 1] else "—"
            f3 = "✅" if f[i, 2] else ""
            f4 = "🏆" if f[i, 3] else ""
            f5 = (f"{f[i,4]*OF.DMG_SCALE:+.0f}{' 🏆' if f[i,5] else ''}"
                  if (f[i, 4] or f[i, 5]) else "")
            L.append(f"| {i} | {label} | {f1} | {f2} | {f3} | {f4} | {f5} | {chosen} |")
        if len(opts) > 14:
            L.append(f"| … | （他 {len(opts)-14} 候補は省略） | | | | | | |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.envs import sdk_adapter
    cards, atks = sdk_adapter.card_table(), sdk_adapter.attack_table()
    key = sys.argv[1] if len(sys.argv) > 1 else "--sample"
    files = battery.game_files(DATA)
    if key == "--sample":
        # 見本: リーサルが実際に出た試合を選ぶ（評価しやすさ優先）
        from ptcg_rl.board_reading import oracle_features as OF
        pick = None
        for f in files[:200]:
            rec = battery.load_game(f)
            for dec in rec["decisions"]:
                if OF.candidate_oracle_features(dec["obs"])[:, 3].any():
                    pick = rec
                    break
            if pick:
                break
        rec = pick or battery.load_game(files[0])
    else:
        rec = battery.load_game(next(f for f in files if f.name.startswith(key)))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        OUT / f"replay_oracle_{rec['meta']['game_key']}.md"
    out.write_text(render_game(rec, cards, atks))
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
