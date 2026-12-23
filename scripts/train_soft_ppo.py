#!/usr/bin/env python
"""Soft Distill v3 → PPO 自己対戦（v3専用）。

BC v3 (bc_soft_distill_v3.pt) で初期化＋KLアンカーし、自己対戦＋ルールベース4種で
教師超え(58%+)を狙う。出力は v3 形式なので `make eval-soft` でそのまま評価できる。

使い方:
  python scripts/train_soft_ppo.py --deck Alakazam
  python scripts/train_soft_ppo.py --deck Alakazam --steps 2000000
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
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--config", default="configs/ppo_soft_v3.yaml")
    ap.add_argument("--init", default=None, help="初期重み（既定=config.bc_checkpoint）")
    ap.add_argument("--resume", action="store_true",
                    help="--init のcheckpointから継続学習（step/特権Criticを復元）。"
                         "特権Critic無しの旧soft_ppo重みならウォームアップで座らせる")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--run-name", default=None,
                    help="TB run名（版管理・フィルタ用）。既定 soft_ppo_v3。"
                         "版ごとに soft_ppo_v3_2 等を指定するとTBで比較・絞り込みできる")
    ap.add_argument("--opponent-pool", default=None,
                    help="相手プール宣言YAML（既定=config.opponent_pool、"
                         "無指定ならルールベース4種）。例 configs/opponent_pool.yaml")
    ap.add_argument("--pool-set", default=None,
                    help="相手プールを名前付き評価軸へ絞る（既定=config."
                         "opponent_pool_set）。例 legacy9")
    ap.add_argument("--require-all-opponents", action="store_true",
                    help="プール内のBC checkpointが1つでも欠けていたら失敗させる"
                         "（既定は警告してスキップ）")
    ap.add_argument("--save-dir", default=None,
                    help="checkpoint保存先。既定 decks/<DECK>/models。"
                         "別系統run（例: 人間アンカー版）は既存soft_ppo_best.ptを"
                         "上書きしないよう専用サブディレクトリを指定すること")
    args = ap.parse_args()

    from ptcg_rl.envs import load_deck
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.ppo import SoftPPOTrainer
    from ptcg_rl.utils import load_config, seed_everything

    cfg_all = load_config(args.config)
    seed_everything(int(cfg_all.get("seed", 42)))
    ppo = dict(cfg_all.get("ppo", {}))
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
    print(f"[soft-ppo] 初期重み: {init}"
          + ("（継続学習）" if args.resume else ""))

    cfg = {
        **ppo,
        "seed": int(cfg_all.get("seed", 42)),
        "device": device,
        "history_events": int(cfg_all.get("history_events", 96)),
        # 残差蒸留の教師（decks/ 配下の相対パス）。residual_teacher=True の重みで必須。
        "residual_rulebase": cfg_all.get("residual_rulebase"),
    }
    # 決定クラス・ゲートは**重み側(model_config.residual_gate)**に書いてあるので
    # ここでは何も渡さない（設定ファイルと重みでゲートが食い違う余地を作らない）。
    if getattr(net.config, "residual_gate", ""):
        print(f"[soft-ppo] 決定クラス・ゲート: {net.config.residual_gate}"
              "（ゲート外はΔ強制ゼロ＝教師と厳密一致）")
    trainer = SoftPPOTrainer(net, deck, cfg)
    if args.resume:
        trainer.resume_from(payload)

    # 相手プール（既定=ルールベース4種）。config か CLI で宣言ファイルを渡すと
    # BC checkpoint を混成できる（docs/相手プール多デッキBC要件.md §0 の
    # 「学習中の相手が実メタの3.4%」問題への対処）。
    pool_cfg = args.opponent_pool or cfg_all.get("opponent_pool")
    opponents = None
    if pool_cfg:
        from ptcg_rl.eval.bc_opponents import load_opponent_pool
        opponents = load_opponent_pool(
            pool_cfg,
            device="cpu",  # 相手推論はCPU（学習GPUを食わない）
            history_events=int(cfg_all.get("history_events", 96)),
            skip_missing=not args.require_all_opponents,
        )
        # 名前付き評価軸へ絞る。load_opponent_pool は宣言ファイル内の**全員**を
        # 読むので、指定しないと軸(@legacy9)の外の相手まで学習に混ざり、
        # 「学習と測定で分布が違う」状態に戻る。
        pool_set = args.pool_set or cfg_all.get("opponent_pool_set")
        if pool_set:
            from ptcg_rl.eval.opponent_pool import load_pool_set
            want = list(load_pool_set(pool_cfg, pool_set))
            missing = [n for n in want if n not in opponents]
            if missing:
                raise SystemExit(
                    f"評価軸 @{pool_set} の相手がプールにありません: {missing}")
            opponents = {n: opponents[n] for n in want}
            print(f"[soft-ppo] 評価軸 @{pool_set} に限定: {list(opponents)}")
        # ホールドアウト（プロトコル §4「評価用の相手で学習するな」）。
        # 正準バッテリーは (相手, シード, 先後) の固定リストなので、後から
        # 相手で切るだけで汎化テストが再測定なしに取れる。
        holdout = list(cfg_all.get("holdout_opponents") or [])
        if holdout:
            unknown = [n for n in holdout if n not in opponents]
            if unknown:
                raise SystemExit(
                    f"holdout_opponents にプール外の名前があります: {unknown}")
            opponents = {k: v for k, v in opponents.items() if k not in holdout}
            if not opponents:
                raise SystemExit("ホールドアウトで学習相手が空になりました")
            print(f"[soft-ppo] ホールドアウト（学習から除外）: {holdout}")
        print(f"[soft-ppo] 相手プール({pool_cfg}): {list(opponents)}")

    # run名（版）ごとに runs/<run> を分ける → TBでデッキ/版フィルタが効く
    run_name = args.run_name or "soft_ppo_v3"
    save_dir = args.save_dir or out.get("save_dir") or f"decks/{args.deck}/models"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    tb_dir = f"decks/{args.deck}/runs/{run_name}"

    trainer.fit(
        total_steps=args.steps if args.steps is not None else int(ppo.get("total_steps", 2000000)),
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
        opponents=opponents,
    )
    print(f"[soft-ppo] 完了 -> {save_dir}/soft_ppo_best.pt")


if __name__ == "__main__":
    main()
