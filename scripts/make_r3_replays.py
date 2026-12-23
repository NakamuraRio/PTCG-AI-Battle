#!/usr/bin/env python
"""R3: リプレイHTML（公式cabt形式・単体で開ける）。README §4-4。

**何を見せたいか**: R3 の主結果は「8列は効かなかった」ことではなく、
**同一レシピ・同一データで torch seed だけを変えると勝率が 12.6pt 散る**ことである。
したがってリプレイも**同一シードの同一試合を、2つの腕で並べる**形にする。

- 腕は `res:<ckpt>@HydrapplePathA/rulebase`（`paired_eval.py` と同じ仕様の実装を借りる）
- 相手・シード・先後は**正準バッテリー bat-v1 のエントリをそのまま使う**
  （900ペア評価と同一の試合＝報告の数字とリプレイが同じ試合を指す）
- 生成物は `decks/HydrapplePathA/replays/cabt_r3_<観点>_<腕>_<相手>_<seed>_<side>.html`

使い方:
  python scripts/make_r3_replays.py --pick decisive --n 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

VIS = _REPO / "assets" / "cabt_visualizer.html"
OUT = _REPO / "decks" / "HydrapplePathA" / "replays"
DECK_CSV = _REPO / "decks" / "HydrapplePathA" / "deck.csv"

ARMS = {
    "rep0_挙動最大": "decks/HydrapplePathA/models/human_v2/r3_g0_curve/f100_rep0.pt",
    "rep1_挙動最小": "decks/HydrapplePathA/models/human_v2/r3_g0_curve/f100_rep1.pt",
    "teacher": None,        # 教師ルールベース単体
}


class _EnvShim:
    def __init__(self, payload: dict) -> None:
        self._p = payload

    def toJSON(self) -> dict:            # noqa: N802（公式APIに合わせる）
        return self._p


def build_arm(ckpt: str | None, deck: list[int]):
    """`res:` 腕（教師同梱NN）または教師そのものの policy を返す。"""
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    sdk_adapter.load_sdk()
    teacher = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]
    if ckpt is None:
        return teacher.agent, getattr(teacher, "reset", lambda: None)
    net, _ = load_checkpoint(ckpt, "cpu")
    pol = SoftDistillPolicy(net, device="cpu", history_events=96, teacher=teacher)

    def policy(obs):
        return list(deck) if obs.get("select") is None else pol(obs)
    return policy, pol.reset


def replay_one(ckpt: str | None, opponent: str, seed: int, side: int):
    """同一シードで1試合を再走し (visualize, rewards, won) を返す。"""
    import random

    import numpy as np
    import torch

    from ptcg_rl.board_reading.rollout import POOL_YAML
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    _, game_mod = sdk_adapter.load_sdk()
    deck = [int(x) for x in DECK_CSV.read_text().split() if x.strip()][:60]
    arm, reset = build_arm(ckpt, deck)
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(POOL_YAML))
    for fn in (reset, getattr(opp_policy, "reset", None)):
        if callable(fn):
            fn()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None
    steps = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        obs = game.step(arm(obs) if game.acting_player == side
                        else opp_policy(obs))
        steps += 1
    winner = game.winner()
    vis = json.loads(game.visualize())
    game.finish()
    rewards = ([1 if p == winner else -1 for p in (0, 1)]
               if winner in (0, 1) else [0, 0])
    return vis, rewards, (winner == side)


def load_reference_spec() -> dict:
    from scripts.make_oracle_cabt_replay import load_reference_spec as f
    return f()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="出す試合数")
    ap.add_argument("--json", default="results/human_v2/r3_replays.json")
    args = ap.parse_args()

    sys.path.insert(0, str(_REPO))
    from make_oracle_cabt_replay import build_payload, load_reference_spec
    from ptcg_rl.eval.cabt_replay import build_replay_html

    if not VIS.exists():
        raise SystemExit(f"公式ビジュアライザが無い: {VIS}")
    ref = load_reference_spec()
    vis_html = VIS.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)

    # 900ペアの結果から「rep0 が勝ち rep1 が負けた試合」を選ぶ
    # ＝ シード分散が勝敗として現れている試合。R3 の主結果そのもの。
    def wins(path):
        d = json.loads(Path(path).read_text())
        lab = [x for x in {g["arm"] for g in d["games"]} if x != "teacher"][0]
        return {(g["opponent"], g["seed"], g["side"]): g["win"]
                for g in d["games"] if g["arm"] == lab}, \
               {(g["opponent"], g["seed"], g["side"]): g["win"]
                for g in d["games"] if g["arm"] == "teacher"}

    w0, teach = wins("results/human_v2/r3_win900_r1winner.json")
    w1, _ = wins("results/human_v2/r3_win900_v35_rep1.json")
    # README §4-4 の①②③を満たす3試合を選ぶ。
    #   ① 教師が勝ち・自分(rep0)が負けた試合
    #   ② 自分(rep0)が勝ち・教師が負けた試合
    #   ③ 狙った現象が最も強く出た試合 ＝ **同一シードで rep0 が勝ち rep1 が負けた試合**
    #      （R3 の主結果はシード分散なので、③はこれで代表させる）
    cats = {
        "①教師勝ち自分負け": [k for k in w0 if teach[k] and not w0[k]],
        "②自分勝ち教師負け": [k for k in w0 if w0[k] and not teach[k]],
        "③シード分散(rep0勝ちrep1負け)": [k for k in w0 if w0[k] and not w1[k]],
    }
    for name, ks in cats.items():
        print(f"[r3-replay] {name}: {len(ks)}件 / 900")
    picks = [(name, sorted(ks)[0]) for name, ks in cats.items() if ks][:args.n]

    made = []
    for label, key in picks:
        opponent, seed, side = key
        for arm_name, ckpt in (("rep0_挙動最大", ARMS["rep0_挙動最大"]),
                               ("rep1_挙動最小", ARMS["rep1_挙動最小"]),
                               ("teacher", None)):
            vis, rewards, won = replay_one(ckpt, opponent, seed, side)
            names = [None, None]
            names[side] = f"PathA {arm_name}(自分)"
            names[1 - side] = f"相手: {opponent}"
            payload = build_payload(vis, rewards, ref,
                                    f"{opponent}_{seed}_{side}")
            html = build_replay_html(
                _EnvShim(payload), vis_html,
                title=(f"R3 {label} / {arm_name} vs {opponent} "
                       f"seed={seed} 自席=player{side} → "
                       f"{'勝ち' if won else '負け'}"),
                agent_names=names)
            tag = label.split("(")[0].replace("①", "1_").replace("②", "2_").replace("③", "3_")
            out = OUT / f"cabt_r3_{tag}_{arm_name}_{opponent}_{seed}_{side}.html"
            out.write_text(html, encoding="utf-8")
            made.append({"file": str(out), "category": label,
                         "arm": arm_name, "opponent": opponent,
                         "seed": seed, "side": side, "won": won,
                         "n_visualize": len(vis)})
            print(f"   → {out.name}  {len(vis)}手 {'勝ち' if won else '負け'}")
    Path(args.json).write_text(json.dumps(
        {"note": "README §4-4 の①②③。各試合を同一シードで "
                 "rep0(挙動最大) / rep1(挙動最小) / 教師 の3腕ぶん出した。"
                 "900ペア評価と同一のバッテリーエントリなので、"
                 "報告の勝率とリプレイは同じ試合を指す。",
         "counts": {k: len(v) for k, v in cats.items()}, "replays": made},
        ensure_ascii=False, indent=1))
    print(f"\n-> {args.json}")


if __name__ == "__main__":
    main()
