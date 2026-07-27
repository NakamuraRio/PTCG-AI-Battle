#!/usr/bin/env python
"""ルールベース教師（rulebase / rulebase_v2）の公式SDKリプレイHTMLを生成する。

replay_turn_search.py のルールベース版。`load_rulebase()` で教師を読み、
kaggle_environments の cabt でサンプル相手4種と対戦させて
decks/<deck>/replays/<prefix>_<opp>.html に保存する（人間のレビュー用）。

--want win を指定すると勝ち試合が出るまで最大 --max-attempts 回まわし、
その1本を保存する（試行回数と実際の勝敗内訳は必ず標準出力に残す＝
チェリーピックであることを隠さない）。

使い方:
  .venv/bin/python scripts/replay_rulebase.py --deck Dragapult \
      --rulebase-dir decks/Dragapult/rulebase_v2 --prefix rbv2 --want win
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

OPPONENTS = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--rulebase-dir", default=None,
                    help="教師ディレクトリ（省略時 decks/<deck>/rulebase）")
    ap.add_argument("--prefix", default="rb", help="出力ファイル名の接頭辞")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--want", choices=["win", "any"], default="win",
                    help="win=勝ち試合が出るまで再試行して保存")
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    from ptcg_rl.data.expert_gen import load_rulebase
    from ptcg_rl.eval.cabt_replay import run_cabt, save_cabt_html
    # 相手ローダは replay_turn_search と共有（opponents/<name>/main.py の公式agent）
    sys.path.insert(0, str(_HERE / "scripts"))
    from replay_turn_search import load_opponent_agent

    _, rb_agent = load_rulebase(args.deck, instance="a",
                                rulebase_dir=args.rulebase_dir)

    out_dir = _HERE / "decks" / args.deck / "replays"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for name in [s.strip() for s in args.opponents.split(",") if s.strip()]:
        opp_agent = load_opponent_agent(name)
        attempts: list[dict] = []
        saved: Path | None = None
        t0 = time.time()

        for k in range(1, args.max_attempts + 1):
            env = run_cabt(rb_agent, opp_agent)
            last = env.steps[-1]
            rw = last[0].get("reward")
            won = bool(rw is not None and rw > 0)
            turns = len(env.steps)
            attempts.append({"attempt": k, "reward": rw, "won": won, "steps": turns})
            print(f"[replay] {name} 試行{k}: reward={rw} ({'WIN' if won else 'LOSE'})",
                  flush=True)
            if args.want == "any" or won:
                out = out_dir / f"{args.prefix}_{name}.html"
                save_cabt_html(env, out)
                saved = out
                break

        if saved is None:  # 勝ちが出なかった → 最後の試合を保存し明示する
            out = out_dir / f"{args.prefix}_{name}.html"
            save_cabt_html(env, out)
            saved = out
            print(f"[replay] {name}: {args.max_attempts}試行で勝ちなし→最終試合を保存",
                  flush=True)

        wins = sum(1 for a in attempts if a["won"])
        summary[name] = {
            "file": str(saved.relative_to(_HERE)),
            "attempts": len(attempts),
            "wins_in_attempts": wins,
            "saved_is_win": attempts[-1]["won"],
            "elapsed_s": round(time.time() - t0, 1),
            "log": attempts,
        }
        print(f"[replay] -> {saved}  (試行{len(attempts)}/勝ち{wins})", flush=True)

    print("\n=== まとめ ===")
    for k, v in summary.items():
        print(f"{k:18s} {v['file']}  試行{v['attempts']}回中{v['wins_in_attempts']}勝 "
              f"/ 保存は{'勝ち' if v['saved_is_win'] else '負け'}試合")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"summary -> {args.out_json}")


if __name__ == "__main__":
    main()
