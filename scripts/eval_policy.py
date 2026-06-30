#!/usr/bin/env python
"""学習済み（またはBC初期化）チェックポイントをスタンドアロンで評価するCLI。

用途:
  - BC単体の実力測定（PPOを適用する前）
  - PPO学習途中のスナップショット比較
  - 最終提出前の品質チェック

測定指標:
  - vs ランダム   : 勝率
  - vs ルールベース4種 : 各勝率・平均ターン・平均サイド取得
  - 合計の実行は eval_all_opponents → 失敗した相手はスキップ

使い方:
  # デフォルト: 最新チェックポイントを全対戦相手で評価
  python scripts/eval_policy.py --deck Alakazam

  # BCチェックポイントを指定
  python scripts/eval_policy.py --deck Alakazam --checkpoint decks/Alakazam/models/bc_init.pt

  # 試合数を増やして精度を上げる
  python scripts/eval_policy.py --deck Alakazam --games 100

  # 結果を JSON ファイルに保存
  python scripts/eval_policy.py --deck Alakazam --out results/eval.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# src/ 配下の ptcg_rl を editable install がなくても使えるよう追加
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))


def _load_net(ckpt: str, hidden: int = 128, card_emb: int = 32):
    import torch
    from ptcg_rl.agents.pointer_policy import PointerActorCritic
    state = torch.load(ckpt, map_location="cpu")
    # save_full() 形式（dict に "net" キー）と policy のみ形式の両対応
    if isinstance(state, dict) and "net" in state:
        state = state["net"]
    net = PointerActorCritic(hidden=hidden, card_emb=card_emb)
    try:
        net.load_state_dict(state)
    except RuntimeError as e:
        raise SystemExit(
            f"[エラー] チェックポイントとアーキテクチャが不一致です。\n"
            f"  チェックポイント: {ckpt}\n"
            f"  指定アーキテクチャ: hidden={hidden}, card_emb={card_emb}\n"
            f"  詳細: {e}\n\n"
            f"  --config または --hidden-dim / --card-emb で学習時と同じ値を指定してください。"
        )
    net.eval()
    return net


def _print_table(results: dict, games: int) -> None:
    print(f"\n{'対戦相手':<22} {'勝率':>6}  {'平均ターン':>10}  {'平均サイド取得':>14}")
    print("-" * 60)
    for name, res in results.items():
        if "error" in res:
            print(f"  {name:<20} SKIP ({res['error'][:40]})")
        else:
            wr = res["winrate"]
            mt = res.get("mean_turns", 0.0)
            mp = res.get("mean_prizes_taken", 0.0)
            wins = int(res.get("wins", wr * games))
            print(f"  {name:<20} {wr:>5.1%}  {mt:>10.1f}  {mp:>14.2f}  ({wins}/{res.get('games', games)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="PTCG RL ポリシー評価スクリプト")
    ap.add_argument("--deck", required=True,
                    help="デッキ名 (decks/<deck>/deck.csv を使用)")
    ap.add_argument("--decks-dir", default="decks",
                    help="デッキルートディレクトリ (デフォルト: decks/)")
    ap.add_argument("--checkpoint", default=None,
                    help="評価するチェックポイントパス。省略時は policy_latest.pt を使用")
    ap.add_argument("--games", type=int, default=40,
                    help="各対戦相手との試合数 (デフォルト: 40)")
    ap.add_argument("--vs-random", action="store_true", default=False,
                    help="ランダムエージェントとも対戦する (デフォルト: 無効)")
    ap.add_argument("--out", default=None,
                    help="評価結果を JSON ファイルに保存するパス")
    ap.add_argument("--config", default="configs/ppo_selfplay.yaml",
                    help="学習設定ファイル（hidden_dim / card_emb の自動検出に使用）")
    ap.add_argument("--hidden-dim", type=int, default=None,
                    help="ネットワークの hidden_dim（省略時は --config から読み取り）")
    ap.add_argument("--card-emb", type=int, default=None,
                    help="カード埋め込みサイズ（省略時は --config から読み取り）")
    ap.add_argument("--quiet", action="store_true",
                    help="テーブル出力を抑制し JSON のみ出力する")
    args = ap.parse_args()

    deck_root = Path(args.decks_dir) / args.deck
    deck_csv = deck_root / "deck.csv"
    if not deck_csv.exists():
        sys.exit(f"デッキファイルが見つかりません: {deck_csv}")

    ckpt = args.checkpoint or str(deck_root / "models" / "policy_latest.pt")
    if not Path(ckpt).exists():
        sys.exit(f"チェックポイントが見つかりません: {ckpt}")

    # アーキテクチャを config から自動検出（CLI 引数で上書き可）
    from ptcg_rl.utils import load_config
    cfg = load_config(args.config) if Path(args.config).exists() else {}
    hidden = args.hidden_dim or cfg.get("policy", {}).get("hidden_dim", 128)
    card_emb = args.card_emb or cfg.get("policy", {}).get("card_emb", 32)

    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval import monitor

    deck = load_deck(str(deck_csv))
    if not args.quiet:
        print(f"  アーキテクチャ  : hidden={hidden}, card_emb={card_emb}  (from {args.config})")
    net = _load_net(ckpt, hidden=hidden, card_emb=card_emb)

    if not args.quiet:
        print(f"\n=== ポリシー評価 ===")
        print(f"  デッキ       : {args.deck}")
        print(f"  チェックポイント: {ckpt}")
        print(f"  試合数/相手  : {args.games}")

    results: dict = {}

    # vs ランダム
    if args.vs_random:
        import random
        from ptcg_rl.envs.ptcg_env import random_policy
        if not args.quiet:
            print("\n[1/2] vs ランダム を評価中...")
        ev = monitor.evaluate(net, deck, games=args.games,
                              opponent_policy=random_policy(random.Random(0)),
                              device="cpu")
        results["random"] = ev
        if not args.quiet:
            print(f"  → 勝率 {ev['winrate']:.1%} ({ev['wins']}/{ev['games']})")

    # vs ルールベース4種
    if not args.quiet:
        print(f"\n[{'2' if args.vs_random else '1'}/{'2' if args.vs_random else '1'}] vs ルールベース4種 を評価中...")
    opp_results = monitor.evaluate_all_opponents(
        net, deck, games_per_opp=args.games, device="cpu")
    results.update(opp_results)

    valid = {k: v for k, v in results.items() if "error" not in v}
    if valid:
        mean_wr = sum(v["winrate"] for v in valid.values()) / len(valid)
        if not args.quiet:
            _print_table(results, args.games)
            print(f"\n  平均勝率 (有効対戦相手): {mean_wr:.1%}")
    else:
        print("[警告] 評価できた対戦相手がありません。"
              "opponents/ ディレクトリが未セットアップの可能性があります。"
              "\n  → python scripts/setup_opponents.py を実行してください。")

    # top-1 / top-3 精度（BC リプレイが提供された場合のみ）
    # NOTE: SDK の visualize_data() フォーマットの replay JSON からの obs_dict 復元は
    #       フォーマット仕様が確定後に parse_replay() を整備する（data/replays.py 参照）。
    #       現時点では勝率のみ測定する。

    # JSON 保存
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"\n結果を保存: {args.out}")


if __name__ == "__main__":
    main()
