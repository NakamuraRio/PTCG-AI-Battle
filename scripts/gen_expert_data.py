#!/usr/bin/env python
"""ルールベースを教師に模倣学習用データを生成する（[[il-rl-plan]] Phase0）。

cg エンジン上で rule-base を 4種サンプル相手＋ミラーに当て、自分(Alakazam)側の
select 決定だけを (obs特徴, rule-baseラベル, 終端報酬) として保存する。

使い方:
  # 既定: 4種+ミラーへ各均等、ε=0.15 探索ロールイン
  python scripts/gen_expert_data.py --deck Alakazam --games 3000

  # 配線確認（小規模）
  python scripts/gen_expert_data.py --deck Alakazam --games 50

  # 相手を絞る / 出力先変更
  python scripts/gen_expert_data.py --deck Alakazam --opponents dragapult,mirror --out data/expert/dbg
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description="模倣学習用 教師データ生成（rule-base）")
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--games", type=int, default=3000, help="総ゲーム数（相手で均等割り）")
    ap.add_argument("--epsilon", type=float, default=0.15, help="探索ロールイン率")
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り相手名（省略時=4種+mirror）。例: dragapult,ionos,mirror")
    ap.add_argument("--out", default=None, help="出力ディレクトリ（既定 data/expert/<deck>）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-size", type=int, default=20000)
    args = ap.parse_args()

    from ptcg_rl.data.expert_gen import generate

    opponents = ([o.strip() for o in args.opponents.split(",") if o.strip()]
                 if args.opponents else None)
    total = generate(
        deck=args.deck, n_games=args.games, epsilon=args.epsilon,
        opponents=opponents, out_dir=args.out, seed=args.seed,
        shard_size=args.shard_size,
    )
    print(f"\n生成完了: {total} サンプル")


if __name__ == "__main__":
    main()
