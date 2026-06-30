#!/usr/bin/env python
"""PBRS 付き PPO 自己対戦トレーナ CLI（デッキ中心レイアウト）。

train_selfplay.py と同じ引数・ディレクトリ構成で動く。
PPOPTCGTrainer → PPOPTCGTrainerPBRS に差し替えただけ。
既存チェックポイント (resume_latest.pt) からそのまま継続学習可能。

例:
  # 新規学習
  python scripts/train_selfplay_pbrs.py --deck Alakazam --steps 2000000

  # 既存チェックポイントから継続（step は上乗せ）
  python scripts/train_selfplay_pbrs.py \\
    --deck Alakazam --resume decks/Alakazam/models/resume_latest.pt --steps 1000000

  # 係数を変えたい場合は configs/ppo_pbrs.yaml を直接編集する
"""
from __future__ import annotations
import argparse
from pathlib import Path

from ptcg_rl.utils import load_config, seed_everything
from ptcg_rl.envs import load_deck
from ptcg_rl.agents.pointer_policy import PointerActorCritic
from ptcg_rl.training.ppo_ptcg_pbrs import PPOPTCGTrainerPBRS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="ver01",
                    help="デッキ名。decks/<deck>/ に入出力をまとめる")
    ap.add_argument("--decks-dir", default="decks", help="デッキ群のルート")
    ap.add_argument("--config", default="configs/ppo_pbrs.yaml",
                    help="PBRS 学習設定（pbrs: セクションで係数指定）")
    ap.add_argument("--deck-file", default=None,
                    help="デッキCSVの明示パス（既定: decks/<deck>/deck.csv）")
    ap.add_argument("--steps", type=int, default=None, help="総環境ステップ（決定数）")
    ap.add_argument("--games-per-iter", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-games", type=int, default=None)
    ap.add_argument("--init", default=None, help="初期重みのみ読込。stepは0から")
    ap.add_argument("--resume", default=None,
                    help="完全再開: 重み+optimizer+step を復元。--steps は追加分")
    ap.add_argument("--run-name", default="pbrs",
                    help="TensorBoard の run 識別名（デフォルト: 'pbrs'）")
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

    # pbrs: セクションの係数を ppo dict にフラット化（PPOPTCGTrainerPBRS.cfg から参照）
    pbrs = cfg.get("pbrs", {})
    ppo["pbrs_prize_coef"] = float(pbrs.get("prize_coef", 0.05))
    ppo["pbrs_hand_coef"] = float(pbrs.get("hand_coef", 0.02))
    ppo["pbrs_draw_bonus_coef"] = float(pbrs.get("draw_bonus_coef", 0.01))

    net = PointerActorCritic(
        hidden=cfg.get("policy", {}).get("hidden_dim", 128),
        card_emb=cfg.get("policy", {}).get("card_emb", 32),
    )
    trainer = PPOPTCGTrainerPBRS(net, load_deck(deck_file), ppo)

    requested = args.steps or int(ppo.get("total_steps", 2000000))
    if args.resume:
        trainer.load_full(args.resume)
        total_steps = trainer.global_step + requested
        print(f"[resume] {args.resume} から復元: step={trainer.global_step} "
              f"-> 目標 {total_steps}（追加 {requested}）")
    else:
        if args.init:
            import torch
            trainer.net.load_state_dict(torch.load(args.init, map_location=trainer.device))
            print(f"[init] 重みのみ読込: {args.init}（stepは0から）")
        total_steps = requested

    print(f"[PBRS] prize_coef={ppo['pbrs_prize_coef']}  "
          f"hand_coef={ppo['pbrs_hand_coef']}  "
          f"draw_bonus_coef={ppo['pbrs_draw_bonus_coef']}")

    run_name = args.run_name
    run_log_dir = deck_root / "runs" / run_name
    run_replay_dir = deck_root / "replays" / run_name
    print(f"[run]  {run_name}  "
          f"(TB: decks/{args.deck}/runs/{run_name}/ | "
          f"replay: decks/{args.deck}/replays/{run_name}/)")

    mon = cfg.get("monitor", {})
    print(f"[deck] {args.deck}  入出力ルート: {deck_root}/")
    trainer.fit(
        total_steps=total_steps,
        games_per_iter=args.games_per_iter or int(ppo.get("games_per_iter", 16)),
        log_dir=str(run_log_dir),
        save_dir=str(deck_root / "models"),
        replay_dir=str(run_replay_dir),
        eval_every=args.eval_every or int(mon.get("eval_every", 5)),
        eval_games=args.eval_games or int(mon.get("eval_games", 40)),
        replay_keep=int(mon.get("replay_keep", 8)),
    )


if __name__ == "__main__":
    main()
