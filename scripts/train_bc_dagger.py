#!/usr/bin/env python
"""DAgger 反復で PointerActorCritic を温める（[[il-rl-plan]] Phase1+）。

純BC(オフライン)は covariate shift に弱く、推論時に学習方策自身が訪れる状態で崩れる。
DAgger は「現方策でロールインして状態分布を進め、その状態を rule-base で再ラベル」して
データを継ぎ足し再学習する。教師が関数(rule-base)なので照会コストはゼロに近い。

パイプライン:
  iter0 : 既存の教師データ(data/expert/<deck>) で BC → net0
  iter k: net_{k-1} でロールイン生成（ラベルは rule-base）→ 全データ集約 → BC → net_k
出力 decks/<deck>/models/bc_init.pt は PPO の --init / --bc-checkpoint にそのまま渡せる。

使い方:
  python scripts/train_bc_dagger.py --deck Alakazam --iters 4 --games 400
  python scripts/train_bc_dagger.py --deck Alakazam --iters 4 --games 400 \
      --p-teacher 0.25 --marwil-beta 0.5
"""
from __future__ import annotations
import argparse
import glob
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))


def _load_all(patterns: list[str]) -> list[dict]:
    from ptcg_rl.data.expert_gen import load_samples
    out: list[dict] = []
    for pat in patterns:
        out.extend(load_samples(pat))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="DAgger 反復による BC 温め")
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--decks-dir", default="decks")
    ap.add_argument("--config", default="configs/bc_pretrain.yaml")
    ap.add_argument("--iters", type=int, default=4, help="DAgger 反復数（iter0=既存BC含む）")
    ap.add_argument("--games", type=int, default=400, help="反復ごとのロールイン生成ゲーム数")
    ap.add_argument("--p-teacher", type=float, default=0.25,
                    help="実行手に教師手を使う確率（残りは現方策でロールイン）")
    ap.add_argument("--epsilon", type=float, default=0.05, help="ロールイン中の一様ランダム率")
    ap.add_argument("--marwil-beta", type=float, default=None,
                    help="MARWILアドバンテージ重み（省略時=config, 0で純BC）")
    ap.add_argument("--base-glob", default=None,
                    help="iter0 の教師データ glob（省略時=data/expert/<deck>/shard_*.pt）")
    ap.add_argument("--opponents", default=None,
                    help="ロールイン相手（カンマ区切り, 省略時=4種+mirror）")
    ap.add_argument("--continue-weights", action="store_true",
                    help="各反復を前段の重みから継続学習する（既定=集約データで新規学習）")
    ap.add_argument("--out", default=None,
                    help="出力チェックポイント（既定 decks/<deck>/models/bc_init.pt）")
    args = ap.parse_args()

    from ptcg_rl.utils import load_config, seed_everything
    from ptcg_rl.data.expert_gen import generate
    from ptcg_rl.training.bc_pointer import train_bc
    from ptcg_rl.agents.pointer_policy import PointerActorCritic, NeuralPolicy

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    bc = dict(cfg.get("bc", {}))
    pol = dict(cfg.get("policy", {}))
    hidden = int(pol.get("hidden_dim", 256))
    card_emb = int(pol.get("card_emb", 64))
    device = cfg.get("device", "auto")
    marwil_beta = (args.marwil_beta if args.marwil_beta is not None
                   else float(bc.get("marwil_beta", 0.0)))
    opponents = ([o.strip() for o in args.opponents.split(",") if o.strip()]
                 if args.opponents else None)

    deck_root = Path(args.decks_dir) / args.deck
    out = args.out or str(deck_root / "models" / "bc_init.pt")
    base_glob = args.base_glob or f"data/expert/{args.deck}/shard_*.pt"
    dagger_root = Path("data") / "expert" / f"{args.deck}_dagger"

    globs = [base_glob]
    if not glob.glob(base_glob):
        base_dir = Path(base_glob).parent  # base_glob と同じ場所に生成する
        print(f"[DAgger] 基礎教師データが無いので生成: {base_dir}")
        generate(deck=args.deck, n_games=args.games, epsilon=args.epsilon,
                 opponents=opponents, out_dir=str(base_dir), seed=seed)

    def _fit(iteration: int, init_state):
        samples = _load_all(globs)
        print(f"[DAgger] iter{iteration}: 学習サンプル {len(samples)}（{len(globs)}ソース）"
              f" marwil_beta={marwil_beta}")
        return train_bc(
            samples, hidden=hidden, card_emb=card_emb,
            epochs=int(bc.get("epochs", 15)), batch_size=int(bc.get("batch_size", 256)),
            lr=float(bc.get("lr", 1e-3)), vf_coef=float(bc.get("vf_coef", 0.5)),
            val_split=float(bc.get("val_split", 0.1)), seed=seed, device=device,
            save_path=out, tb_dir=str(deck_root / "runs" / f"bc_dagger_it{iteration}"),
            marwil_beta=marwil_beta,
            init_state=init_state if args.continue_weights else None,
        )

    # iter0: 既存(あるいは今生成した)データで純粋な出発点を作る
    net = _fit(0, None)

    # iter1..: 現方策でロールインして再ラベル → 集約再学習
    for it in range(1, args.iters):
        roll_in = NeuralPolicy(net.to("cpu").eval(), device="cpu", deterministic=False)
        out_dir = dagger_root / f"it{it:02d}"
        print(f"[DAgger] iter{it}: ロールイン生成 games={args.games} "
              f"p_teacher={args.p_teacher} -> {out_dir}")
        generate(deck=args.deck, n_games=args.games, epsilon=args.epsilon,
                 opponents=opponents, out_dir=str(out_dir), seed=seed + it,
                 roll_in=roll_in, p_teacher=args.p_teacher)
        globs.append(str(out_dir / "shard_*.pt"))
        net = _fit(it, net.state_dict())

    print(f"\n[DAgger] 完了 -> {out}")
    print("  評価: make eval DECK={0} AGENT=policy GAMES=100 \\\n"
          "        CHECKPOINT={1} OUT=results/{0}_bc_eval.json".format(args.deck, out))


if __name__ == "__main__":
    main()
