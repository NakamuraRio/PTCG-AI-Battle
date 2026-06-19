#!/usr/bin/env python
"""デッキごとのPPO自己対戦を実行するCLI（デッキ中心レイアウト）。

成果物はすべて decks/<deck>/ 配下にまとまる:
  decks/<deck>/deck.csv   入力デッキ（カードIDリスト）
  decks/<deck>/runs/      TensorBoard ログ（学習進捗）
  decks/<deck>/models/    チェックポイント
  decks/<deck>/replays/   試合リプレイ（HTML/JSON）

例:
  python scripts/train_selfplay.py --deck ver01 --steps 2000000
  python scripts/train_selfplay.py --deck ver02 --steps 1000000 --games-per-iter 32
監視:
  tensorboard --logdir decks --port 6006   # 全デッキの戦績・μ・損失・挙動を比較
  リプレイ: python scripts/cabt_replay.py --deck ver01   # 公式SDK描画のHTML
            python scripts/show_replay.py decks/ver01/replays/step_xxx.json
"""
from __future__ import annotations
import argparse
from pathlib import Path

from ptcg_rl.utils import load_config, seed_everything
from ptcg_rl.envs import load_deck
from ptcg_rl.agents.pointer_policy import PointerActorCritic
from ptcg_rl.training.ppo_ptcg import PPOPTCGTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="ver01",
                    help="デッキ名。decks/<deck>/ に入出力をまとめる")
    ap.add_argument("--decks-dir", default="decks", help="デッキ群のルート")
    ap.add_argument("--config", default="configs/ppo_selfplay.yaml",
                    help="共通の学習設定（全デッキ共通。将来デッキ別に分岐可）")
    ap.add_argument("--deck-file", default=None,
                    help="デッキCSVの明示パス（既定: decks/<deck>/deck.csv）")
    ap.add_argument("--steps", type=int, default=None, help="総環境ステップ（決定数）")
    ap.add_argument("--games-per-iter", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None, help="評価する更新間隔")
    ap.add_argument("--eval-games", type=int, default=None)
    ap.add_argument("--init", default=None, help="初期重みのみ読込(--init)。新規扱いでstepは0から")
    ap.add_argument("--resume", default=None,
                    help="完全再開: 重み+optimizer+step を復元(resume_latest.pt)。--steps は追加分")
    args = ap.parse_args()

    deck_root = Path(args.decks_dir) / args.deck
    deck_file = args.deck_file or str(deck_root / "deck.csv")
    if not Path(deck_file).exists():
        raise SystemExit(f"デッキCSVが見つかりません: {deck_file}\n"
                         f"  decks/{args.deck}/deck.csv を用意してください。")

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))
    ppo = dict(cfg.get("ppo", {}))
    ppo["device"] = cfg.get("device", "auto")

    net = PointerActorCritic(
        hidden=cfg.get("policy", {}).get("hidden_dim", 128),
        card_emb=cfg.get("policy", {}).get("card_emb", 32),
    )
    trainer = PPOPTCGTrainer(net, load_deck(deck_file), ppo)

    requested = args.steps or int(ppo.get("total_steps", 200000))
    if args.resume:
        trainer.load_full(args.resume)
        total_steps = trainer.global_step + requested   # 追加分を上乗せ
        print(f"[resume] {args.resume} から復元: step={trainer.global_step} "
              f"-> 目標 {total_steps}（追加 {requested}）")
    else:
        if args.init:
            import torch
            trainer.net.load_state_dict(torch.load(args.init, map_location=trainer.device))
            print(f"[init] 重みのみ読込: {args.init}（stepは0から）")
        total_steps = requested

    mon = cfg.get("monitor", {})
    print(f"[deck] {args.deck}  入出力ルート: {deck_root}/")
    trainer.fit(
        total_steps=total_steps,
        games_per_iter=args.games_per_iter or int(ppo.get("games_per_iter", 16)),
        log_dir=str(deck_root / "runs"),
        save_dir=str(deck_root / "models"),
        replay_dir=str(deck_root / "replays"),
        eval_every=args.eval_every or int(mon.get("eval_every", 5)),
        eval_games=args.eval_games or int(mon.get("eval_games", 40)),
        replay_keep=int(mon.get("replay_keep", 8)),
    )


if __name__ == "__main__":
    main()
