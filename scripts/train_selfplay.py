#!/usr/bin/env python
"""デッキごとのPPO自己対戦を実行するCLI（デッキ中心レイアウト）。

成果物はすべて decks/<deck>/ 配下にまとまる:
  decks/<deck>/deck.csv              入力デッキ（カードIDリスト）
  decks/<deck>/runs/<run-name>/      TensorBoard ログ（run ごとに分離）
  decks/<deck>/models/               チェックポイント（run 間で共有）
  decks/<deck>/replays/<run-name>/   試合リプレイ（run ごとに分離）

TensorBoard で同デッキの複数 run を比較する:
  tensorboard --logdir decks --port 6006
  → "Alakazam/selfplay" と "Alakazam/pfsp_v2" が別 run として並ぶ

例:
  # デフォルト run 名（config から自動決定: selfplay / pfsp）
  python scripts/train_selfplay.py --deck Alakazam --steps 2000000

  # run 名を明示（同デッキで比較したい場合）
  python scripts/train_selfplay.py --deck Alakazam --run-name pfsp_v2 --steps 2000000

  # BC 正則化を追加
  python scripts/train_selfplay.py --deck Alakazam --bc-checkpoint decks/Alakazam/models/bc_init.pt

  # 再開（同じ run 名を指定することで同じ TensorBoard 曲線に続きが描かれる）
  python scripts/train_selfplay.py --deck Alakazam --run-name selfplay \\
      --resume decks/Alakazam/models/resume_latest.pt --steps 1000000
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
    # フェーズ2/4: BC チェックポイント（CLI で上書き可）
    ap.add_argument("--bc-checkpoint", default=None,
                    help="BC チェックポイントのパス（KL ログ/正則化用）。"
                         "configs の kl_reg.bc_checkpoint より優先される")
    ap.add_argument("--run-name", default=None,
                    help="TensorBoard の run 識別名。省略時は config から自動決定 "
                         "（league.enabled=true → 'pfsp'、それ以外 → 'selfplay'）。"
                         "同デッキで複数の手法/バージョンを比較したい場合に指定する")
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
    ppo["seed"] = cfg.get("seed", 42)

    # ---- run 名の決定（TensorBoard で同デッキ内の複数 run を色分けする基盤）----
    def _auto_run_name() -> str:
        if cfg.get("league", {}).get("enabled", False):
            return "pfsp"
        if (cfg.get("kl_reg", {}).get("bc_checkpoint")
                or args.bc_checkpoint):
            return "kl_reg"
        return "selfplay"

    run_name = args.run_name or _auto_run_name()
    # TensorBoard ログとリプレイは run ごとに分離。モデルは run 間で共有（提出単位はデッキ）
    run_log_dir = deck_root / "runs" / run_name
    run_replay_dir = deck_root / "replays" / run_name
    print(f"[run]  {run_name}  "
          f"(TB: decks/{args.deck}/runs/{run_name}/ | "
          f"replay: decks/{args.deck}/replays/{run_name}/)")

    net = PointerActorCritic(
        hidden=cfg.get("policy", {}).get("hidden_dim", 128),
        card_emb=cfg.get("policy", {}).get("card_emb", 32),
    )
    trainer = PPOPTCGTrainer(net, load_deck(deck_file), ppo)

    requested = args.steps or int(ppo.get("total_steps", 200000))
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

    # ---- フェーズ3: PFSP リーグ構築 ----
    league_cfg = cfg.get("league", {})
    pfsp_league = None
    pfsp_snapshot_every = int(league_cfg.get("snapshot_every", 20000))
    if league_cfg.get("enabled", False):
        from ptcg_rl.training.pfsp_league import PFSPLeague
        pfsp_league = PFSPLeague(
            pool_size=int(league_cfg.get("pool_size", 10)),
            alpha=float(league_cfg.get("alpha", 1.0)),
            eps=float(league_cfg.get("eps", 0.1)),
            self_play_ratio=float(league_cfg.get("self_play_ratio", 0.5)),
            seed=cfg.get("seed", 42),
            # neural スナップショットをメイン net と同一アーキで復元するため次元を渡す
            net_kwargs={
                "hidden": cfg.get("policy", {}).get("hidden_dim", 128),
                "card_emb": cfg.get("policy", {}).get("card_emb", 32),
            },
        )
        opp_cfg = league_cfg.get("opponents", {})
        if opp_cfg.get("random", False):
            pfsp_league.add_random()
            print("[PFSP] ランダムエージェントをプールに追加")
        if opp_cfg.get("rule_based", True):
            try:
                from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES
                for opp_name in OPPONENT_NAMES:
                    pfsp_league.add_rule_based(opp_name)
                print(f"[PFSP] ルールベース {len(OPPONENT_NAMES)} 種をプールに追加: "
                      f"{list(OPPONENT_NAMES.keys())}")
            except Exception as e:
                print(f"[PFSP 警告] ルールベース追加失敗（未セットアップ？）: {e}")
        print(f"[PFSP] 初期プール: {len(pfsp_league)} 種 | "
              f"自己対戦比率={pfsp_league.self_play_ratio:.0%} | "
              f"α={pfsp_league.alpha} ε={pfsp_league.eps}")
    else:
        print("[PFSP] 無効（configs の league.enabled: false）")

    # ---- フェーズ2/4: BC KL 正則化設定 ----
    kl_cfg = cfg.get("kl_reg", {})
    bc_ckpt = args.bc_checkpoint or kl_cfg.get("bc_checkpoint") or None
    kl_coef = float(kl_cfg.get("kl_coef", 0.0))
    kl_coef_end = float(kl_cfg.get("kl_coef_end", 0.0))
    kl_decay_steps = int(kl_cfg.get("kl_decay_steps", 0))
    if bc_ckpt:
        print(f"[KL-BC] BC チェックポイント: {bc_ckpt}")
        print(f"[KL-BC] β={kl_coef}  → {kl_coef_end} over {kl_decay_steps} steps")
    else:
        print("[KL-BC] BC チェックポイント未指定（KL ログ/正則化は無効）")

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
        bc_checkpoint=bc_ckpt,
        kl_coef=kl_coef,
        kl_coef_end=kl_coef_end,
        kl_decay_steps=kl_decay_steps,
        pfsp_league=pfsp_league,
        pfsp_snapshot_every=pfsp_snapshot_every,
    )


if __name__ == "__main__":
    main()
