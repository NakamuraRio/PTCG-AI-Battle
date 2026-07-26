#!/usr/bin/env python
"""人間/LLMデモ対局セッションのコンボ収量分析。

human_play_cli の記録（decisions.jsonl）から、人間介入ライン（HSD-RC）の
Gate判定に使うドメイン指標を算出する。判定軸は勝率ではなく
「良いコンボ状態にどれだけ到達したか」（docs/人間介入学習ライン設計案.md）。

指標（analyze_battle_logs.py と同じ検出規則）:
  - アドレナブレイン発動回数/試合・発動ゼロ試合率（2M基準: 在場試合の52%がゼロ）
  - 悪エネルギーの装着先（マシマシラ正着 vs 誤装着。2M基準: 誤装着59%）
  - ファントムダイブ使用回数（3回以上=全勝の実測がある鍵指標）
  - 要所決定の実行者内訳（human/llm/policy）

使い方:
  .venv/bin/python scripts/analyze_demo_sessions.py data/human_matches/<session>...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# analyze_battle_logs.py と同一の定数
CID_MUNKIDORI = 112
CID_DARK_ENERGY = 7
ATTACK_PHANTOM_DIVE = 154
CTX_REMOVE_DMG = 16          # アドレナブレイン発動開始（移動元選択）
CTX_ATTACH_TARGET = 21
OPT_ATTACH, OPT_ATTACK = 8, 13


def _card_id_at(cur: dict, player: int, area: int, index: int) -> int:
    from ptcg_rl.envs.sdk_adapter import _card_at
    c = _card_at(cur, player, area, index)
    return int(c.get("id", 0)) if c else 0


def analyze_game(match_dir: Path) -> dict | None:
    dec_path = match_dir / "decisions.jsonl"
    if not dec_path.exists():
        return None
    meta = json.loads((match_dir / "meta.json").read_text())
    me = int(meta.get("human_side", 0))
    g = {
        "dir": str(match_dir), "opponent": meta.get("opponent"),
        "adrena_uses": 0, "dark_attach_munki": 0, "dark_attach_other": 0,
        "dive_uses": 0, "sources": Counter(), "stop_sources": Counter(),
    }
    result_path = match_dir / "result.json"
    if result_path.exists():
        r = json.loads(result_path.read_text())
        g["win"] = (r.get("winner") == me and not r.get("aborted"))
        g["aborted"] = r.get("aborted", False)
    for line in dec_path.open(encoding="utf-8"):
        row = json.loads(line)
        if row["player"] != me:
            continue
        g["sources"][row["source"]] += 1
        obs = row["obs"]
        sel = obs.get("select") or {}
        cur = obs.get("current") or {}
        ctx = int(sel.get("context", -1))
        options = sel.get("option") or []
        eff = sel.get("effect") or {}
        if row["source"] in ("human", "llm"):
            g["stop_sources"][ctx] += 1
        # アドレナブレイン: effect=マシマシラ の移動元選択が発動1回
        if int(eff.get("id", 0)) == CID_MUNKIDORI and ctx == CTX_REMOVE_DMG:
            g["adrena_uses"] += 1
        # 悪エネ装着先: main/装着系での ATTACH 選択を解決
        for i in row["chosen"]:
            if i >= len(options):
                continue
            o = options[i]
            if int(o.get("type", -1)) == OPT_ATTACH:
                src = _card_id_at(cur, row["player"], int(o.get("area", -1)),
                                  int(o.get("index", -1)))
                if src == CID_DARK_ENERGY:
                    dst = _card_id_at(cur, row["player"],
                                      int(o.get("inPlayArea", -1)),
                                      int(o.get("inPlayIndex", -1)))
                    key = ("dark_attach_munki" if dst == CID_MUNKIDORI
                           else "dark_attach_other")
                    g[key] += 1
            elif (int(o.get("type", -1)) == OPT_ATTACK
                  and int(o.get("attackId", -1)) == ATTACK_PHANTOM_DIVE):
                g["dive_uses"] += 1
    return g


def _llm_valid(match_dir: Path, max_fallback: float) -> bool:
    """LLMデモ試合の有効性: フォールバック率が閾値未満（H7 §7の規律）。"""
    p = match_dir / "llm_stats.json"
    if not p.exists():
        return False
    s = json.loads(p.read_text())
    return s.get("fallback_rate", 1.0) <= max_fallback


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="セッションdir（複数可）")
    ap.add_argument("--json", default=None, help="集計JSONの保存先")
    ap.add_argument("--require-llm", type=float, default=None, metavar="MAX_FB",
                    help="LLM試合のみ集計し、フォールバック率がこの値以下の"
                         "試合に限定（例: 0.2。サーバ障害中の汚染試合を除外）")
    args = ap.parse_args()

    games = []
    for s in args.sessions:
        for d in sorted(Path(s).glob("game*")):
            if args.require_llm is not None and not _llm_valid(d, args.require_llm):
                continue
            g = analyze_game(d)
            if g and not g.get("aborted"):
                games.append(g)
    if not games:
        raise SystemExit("有効な対局が見つかりません")

    n = len(games)
    dark_total = sum(g["dark_attach_munki"] + g["dark_attach_other"] for g in games)
    summary = {
        "games": n,
        "win_rate": sum(bool(g.get("win")) for g in games) / n,
        "アドレナ発動/試合_mean": sum(g["adrena_uses"] for g in games) / n,
        "アドレナ発動ゼロ試合率": sum(g["adrena_uses"] == 0 for g in games) / n,
        "悪エネ装着_マシマシラ正着": sum(g["dark_attach_munki"] for g in games),
        "悪エネ装着_誤装着": sum(g["dark_attach_other"] for g in games),
        "悪エネ誤装着率": (sum(g["dark_attach_other"] for g in games) / dark_total
                          if dark_total else None),
        "ダイブ使用/試合_mean": sum(g["dive_uses"] for g in games) / n,
        "ダイブ3回以上試合率": sum(g["dive_uses"] >= 3 for g in games) / n,
        "決定内訳": dict(sum((g["sources"] for g in games), Counter())),
        "要所context内訳": dict(sum((g["stop_sources"] for g in games), Counter())),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"summary": summary, "games": [
                {k: (dict(v) if isinstance(v, Counter) else v)
                 for k, v in g.items()} for g in games]},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"saved -> {args.json}")


if __name__ == "__main__":
    main()
