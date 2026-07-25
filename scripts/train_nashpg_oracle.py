#!/usr/bin/env python
"""H8-W2: NashPG＋PerfectDou式オラクル中間報酬（v3専用・train_nashpg と同流儀）。

BC v3 で初期化し、π_ref 正則化（NashPG）に加えて「最短リーサル距離」差分の
PBRS shaping を毎手の中間報酬として与える（docs/H8_自律検証要件.md W2）。
距離近似・方策不変性の設計は src/ptcg_rl/soft_distill_v3/oracle_reward.py の
docstring 参照。出力は v3 形式なので `make eval-soft` / train_exploiter.py が
そのまま使える。

使い方:
  python scripts/train_nashpg_oracle.py --deck Dragapult              # 本走 (600k)
  python scripts/train_nashpg_oracle.py --deck Dragapult --steps 2000 \
      --config <smoke用yaml> --save-dir <退避先> --tb-dir <退避先>     # smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--config", default="configs/nashpg_oracle_dragapult.yaml")
    ap.add_argument("--init", default=None, help="初期重み（既定=config.bc_checkpoint）")
    ap.add_argument("--resume", action="store_true",
                    help="--init のcheckpointから継続学習（step/特権Criticを復元）")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--run-name", default=None,
                    help="TB run名（版管理・フィルタ用）。既定 nashpg_oracle_v1")
    ap.add_argument("--save-dir", default=None,
                    help="checkpoint保存先。既定 decks/<DECK>/models/nashpg_oracle_v1。"
                         "既存 nashpg_v1 / soft_ppo_best.pt を上書きしないため専用ディレクトリ")
    ap.add_argument("--tb-dir", default=None,
                    help="TensorBoardログ先（既定 decks/<DECK>/runs/<run名>。smoke退避用）")
    args = ap.parse_args()

    from ptcg_rl.envs import load_deck
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.oracle_reward import OracleNashPGTrainer
    from ptcg_rl.utils import load_config, seed_everything

    cfg_all = load_config(args.config)
    seed_everything(int(cfg_all.get("seed", 42)))
    ppo = dict(cfg_all.get("ppo", {}))
    nash = dict(cfg_all.get("nashpg", {}))
    oracle = dict(cfg_all.get("oracle", {}))
    kl = dict(cfg_all.get("kl_reg", {}))
    pbrs = dict(cfg_all.get("pbrs", {}))
    ev = dict(cfg_all.get("eval", {}))
    out = dict(cfg_all.get("output", {}))

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    bc_ckpt = cfg_all.get("bc_checkpoint")
    init = args.init or bc_ckpt
    if not init or not Path(init).exists():
        raise SystemExit(
            f"初期重みが見つかりません: {init}\n"
            f"先に BC v3 を学習してください: make bc-soft-bg DECK={args.deck}")

    device = str(cfg_all.get("device", "auto"))
    net, payload = load_checkpoint(init, device if device != "auto" else "cpu")
    print(f"[nashpg-oracle] 初期重み: {init}"
          + ("（継続学習）" if args.resume else ""))

    # nashpg / oracle 節（nashpg_eta / oracle_coef 等）を cfg へ平坦マージ
    cfg = {
        **ppo,
        **nash,
        **oracle,
        "seed": int(cfg_all.get("seed", 42)),
        "device": device,
        "history_events": int(cfg_all.get("history_events", 96)),
    }
    trainer = OracleNashPGTrainer(net, deck, cfg)
    if args.resume:
        trainer.resume_from(payload)

    # run名（版）ごとに runs/<run> を分ける → TBでデッキ/版フィルタが効く
    run_name = args.run_name or "nashpg_oracle_v1"
    save_dir = args.save_dir or out.get("save_dir") or f"decks/{args.deck}/models/nashpg_oracle_v1"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    tb_dir = args.tb_dir or f"decks/{args.deck}/runs/{run_name}"

    trainer.fit(
        total_steps=args.steps if args.steps is not None else int(ppo.get("total_steps", 600000)),
        games_per_iter=int(ppo.get("games_per_iter", 48)),
        save_dir=save_dir,
        tb_dir=tb_dir,
        eval_every=int(ev.get("eval_every", 10)),
        eval_games=int(ev.get("eval_games", 40)),
        bc_checkpoint=bc_ckpt,
        kl_coef=float(kl.get("kl_coef", 0.0)),
        kl_coef_end=float(kl.get("kl_coef_end", 0.0)),
        kl_decay_steps=int(kl.get("kl_decay_steps", 0)),
        pbrs_checkpoint=pbrs.get("phi_checkpoint"),
        pbrs_coef=float(pbrs.get("lambda_coef", 0.0)),
        pbrs_coef_end=float(pbrs.get("lambda_coef_end", 0.0)),
        pbrs_decay_steps=int(pbrs.get("lambda_decay_steps", 0)),
    )
    print(f"[nashpg-oracle] 完了 -> {save_dir}/soft_ppo_best.pt")


if __name__ == "__main__":
    main()
